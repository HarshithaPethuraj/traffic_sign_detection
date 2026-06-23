"""
Traffic Sign Detection - SSD (from scratch) vs YOLOv8
Streamlit demo app for Hugging Face Spaces.

Upload a traffic-sign image and see both detectors run side by side,
plus a robustness demo under simulated adverse driving conditions.

Required files in the same folder:
  - ssd_traffic.pth       (SSD state_dict saved from the notebook)
  - yolov8_traffic.pt     (YOLOv8 best.pt copied from yolo_runs/.../weights/)
  - config.json           (optional - anchor settings; sensible defaults used if absent)
"""

import os
import io
import json
import math
import numpy as np
from PIL import Image

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import cv2

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
st.set_page_config(page_title="Traffic Sign Detection - SSD vs YOLOv8", layout="wide")

DEVICE = "cpu"            # HF Spaces free tier is CPU-only
IMG_SSD = 300
NUM_CLASSES = 43

GTSRB_NAMES = ['20_speed','30_speed','50_speed','60_speed','70_speed','80_speed',
 'end_80','100_speed','120_speed','no_overtaking','no_overtaking_trucks',
 'priority_road_next','priority_road','yield','stop','no_vehicles',
 'no_trucks','no_entry','danger','left_curve','right_curve','double_curve',
 'bumpy_road','slippery_road','road_narrows','road_work','traffic_signals',
 'pedestrians','children','bicycles','snow_ice','wild_animals','end_limits',
 'turn_right','turn_left','straight_only','straight_or_right','straight_or_left',
 'keep_right','keep_left','roundabout','end_no_overtaking','end_no_overtaking_trucks']

# anchor settings - overridable via config.json so the decode matches training
DEFAULT_CFG = {"num_anchors": 4, "scales": [0.2, 0.5], "aspect_ratios": [1, 2, 0.5, 3]}
if os.path.exists("config.json"):
    with open("config.json") as f:
        DEFAULT_CFG.update(json.load(f))
NUM_ANCHORS = DEFAULT_CFG["num_anchors"]

# ----------------------------------------------------------------------
# SSD (rebuilt from scratch - same architecture as the notebook)
# ----------------------------------------------------------------------
class SSD(nn.Module):
    def __init__(self, num_classes, num_anchors=4):
        super().__init__()
        vgg = torchvision.models.vgg16(weights=None).features
        self.backbone = nn.Sequential(*list(vgg.children())[:23])
        self.extra = nn.Sequential(
            nn.Conv2d(512, 256, 1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.nc = num_classes + 1
        self.na = num_anchors
        self.loc1 = nn.Conv2d(512, num_anchors * 4, 3, padding=1)
        self.cls1 = nn.Conv2d(512, num_anchors * self.nc, 3, padding=1)
        self.loc2 = nn.Conv2d(512, num_anchors * 4, 3, padding=1)
        self.cls2 = nn.Conv2d(512, num_anchors * self.nc, 3, padding=1)

    def features(self, x):
        f1 = self.backbone(x)
        f2 = self.extra(f1)
        return f1, f2

    def forward(self, x):
        f1, f2 = self.features(x)
        locs, clss = [], []
        for f, lh, ch in [(f1, self.loc1, self.cls1), (f2, self.loc2, self.cls2)]:
            B = f.size(0)
            locs.append(lh(f).permute(0, 2, 3, 1).reshape(B, -1, 4))
            clss.append(ch(f).permute(0, 2, 3, 1).reshape(B, -1, self.nc))
        return torch.cat(locs, 1), torch.cat(clss, 1)


def center_to_corner(b):
    return torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


def make_default_boxes(specs):
    boxes = []
    for grid, scale, ars in specs:
        for i in range(grid):
            for j in range(grid):
                cx = (j + 0.5) / grid
                cy = (i + 0.5) / grid
                for ar in ars:
                    boxes.append([cx, cy, scale * math.sqrt(ar), scale / math.sqrt(ar)])
    return torch.tensor(boxes, dtype=torch.float32).clamp(1e-4, 1)


def box_iou(a, b):
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.45):
    keep = []
    idx = scores.argsort(descending=True)
    while idx.numel() > 0:
        i = idx[0].item()
        keep.append(i)
        if idx.numel() == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[idx[1:]]).squeeze(0)
        idx = idx[1:][ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long)


@st.cache_resource
def load_models():
    ssd = SSD(NUM_CLASSES, NUM_ANCHORS).to(DEVICE)
    if os.path.exists("ssd_traffic.pth"):
        ssd.load_state_dict(torch.load("ssd_traffic.pth", map_location=DEVICE))
    ssd.eval()
    # derive feature grids dynamically so anchors align with predictions
    with torch.no_grad():
        f1, f2 = ssd.features(torch.randn(1, 3, IMG_SSD, IMG_SSD))
    g1, g2 = f1.shape[-1], f2.shape[-1]
    ars = DEFAULT_CFG["aspect_ratios"][:NUM_ANCHORS]
    specs = [(g1, DEFAULT_CFG["scales"][0], ars), (g2, DEFAULT_CFG["scales"][1], ars)]
    defaults = make_default_boxes(specs)
    default_corner = center_to_corner(defaults)

    yolo = None
    if os.path.exists("yolov8_traffic.pt"):
        from ultralytics import YOLO
        yolo = YOLO("yolov8_traffic.pt")
    return ssd, default_corner, yolo


def ssd_detect(ssd, default_corner, img_rgb, conf_thr=0.3, iou_thr=0.45):
    t = cv2.resize(img_rgb, (IMG_SSD, IMG_SSD)).astype("float32").transpose(2, 0, 1) / 255.
    t = torch.from_numpy(t).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        loc_p, cls_p = ssd(t)
    boxes = default_corner + loc_p[0]
    scores = F.softmax(cls_p[0], dim=1)
    conf, cls = scores[:, 1:].max(1)
    mask = conf > conf_thr
    boxes, conf, cls = boxes[mask].clamp(0, 1), conf[mask], cls[mask]
    if boxes.numel() == 0:
        return []
    keep = nms(boxes, conf, iou_thr)
    out = []
    for k in keep:
        b = boxes[k]
        out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                    GTSRB_NAMES[int(cls[k])], float(conf[k])))
    return out


def draw_detections(img_rgb, dets, color=(0, 120, 255)):
    img = img_rgb.copy()
    H, W = img.shape[:2]
    for x1, y1, x2, y2, name, score in dets:
        p1 = (int(x1 * W), int(y1 * H))
        p2 = (int(x2 * W), int(y2 * H))
        cv2.rectangle(img, p1, p2, color, 2)
        cv2.putText(img, f"{name} {score:.2f}", (p1[0], max(14, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


# adverse-condition transforms on an RGB uint8 image
def cond_clean(img): return img
def cond_lowlight(img): return (img.astype("float32") * 0.35).clip(0, 255).astype("uint8")
def cond_blur(img): return cv2.GaussianBlur(img, (9, 9), 0)
def cond_fog(img): return (img.astype("float32") * 0.5 + 200 * 0.5).clip(0, 255).astype("uint8")
def cond_noise(img):
    return (img.astype("float32") + np.random.randn(*img.shape) * 30).clip(0, 255).astype("uint8")

CONDITIONS = {"Clean": cond_clean, "Low light": cond_lowlight, "Motion blur": cond_blur,
              "Fog": cond_fog, "Sensor noise": cond_noise}

# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("Traffic Sign Detection - SSD (from scratch) vs YOLOv8")
st.markdown(
    "Upload a traffic-sign image. The app runs a **from-scratch SSD** and a "
    "**YOLOv8** detector side by side, and lets you stress-test them under "
    "simulated adverse driving conditions."
)

with st.spinner("Loading models..."):
    ssd, default_corner, yolo = load_models()

missing = []
if not os.path.exists("ssd_traffic.pth"):
    missing.append("ssd_traffic.pth")
if not os.path.exists("yolov8_traffic.pt"):
    missing.append("yolov8_traffic.pt")
if missing:
    st.warning("Missing model file(s): " + ", ".join(missing) +
               ". Save them from the notebook and add them to this folder.")

col_l, col_r = st.columns([1, 2])
with col_l:
    up = st.file_uploader("Traffic sign image", type=["png", "jpg", "jpeg", "ppm"])
    condition = st.selectbox("Driving condition", list(CONDITIONS.keys()))
    conf_thr = st.slider("SSD confidence threshold", 0.05, 0.9, 0.3, 0.05)

if up is not None:
    img = np.array(Image.open(io.BytesIO(up.read())).convert("RGB"))
    img = CONDITIONS[condition](img)

    ssd_dets = ssd_detect(ssd, default_corner, img, conf_thr=conf_thr)
    ssd_img = draw_detections(img, ssd_dets, color=(0, 120, 255))

    yolo_img = img.copy()
    yolo_dets = []
    if yolo is not None:
        res = yolo.predict(img, verbose=False, conf=0.25)[0]
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxyn[0].tolist()
            name = GTSRB_NAMES[int(b.cls)] if int(b.cls) < len(GTSRB_NAMES) else str(int(b.cls))
            yolo_dets.append((x1, y1, x2, y2, name, float(b.conf)))
        yolo_img = draw_detections(img, yolo_dets, color=(0, 200, 0))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("SSD (from scratch)")
        st.image(ssd_img, use_column_width=True)
        st.caption(f"{len(ssd_dets)} detection(s)")
        for *_, name, score in ssd_dets:
            st.write(f"- {name}: {score:.2f}")
    with c2:
        st.subheader("YOLOv8")
        st.image(yolo_img, use_column_width=True)
        st.caption(f"{len(yolo_dets)} detection(s)")
        for *_, name, score in yolo_dets:
            st.write(f"- {name}: {score:.2f}")

    if condition != "Clean":
        st.info(f"Condition applied: **{condition}**. Compare detections to the clean "
                f"image to see how each detector degrades - the core ADAS safety question.")
else:
    st.info("Upload an image to begin. Try the same sign under different conditions "
            "to compare detector robustness.")

st.markdown("---")
st.caption("PRAICP-1002 - Harshitha Pethuraj | SSD built from scratch (PyTorch) "
           "benchmarked against YOLOv8 | GTSRB dataset")
