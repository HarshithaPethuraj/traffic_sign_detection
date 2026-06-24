---
title: Traffic Sign Detection - SSD vs YOLOv8
emoji: 🚦
colorFrom: indigo
colorTo: green
sdk: streamlit
sdk_version: 1.39.0
app_file: app.py
pinned: false
---

# 🚦 Traffic Sign Detection - SSD (from scratch) vs YOLOv8

> An ADAS perception study that answers a question every autonomous-driving team
> faces: build the detector from scratch, or use the state of the art - and what
> does each cost in accuracy, speed, and robustness?

**Live demo:** https://huggingface.co/spaces/harshithapethuraj/traffic-sign-detection
**Notebook:** PRAICP-1002-Traffic-Sign-Detection.ipynb
**Built by:** Harshitha Pethuraj | DataMites AIE Capstone - PRAICP-1002

---

## The Problem

Traffic sign detection is a safety-critical perception task in every autonomous
driving and ADAS system. A detector that works in clear daylight but fails under
fog, blur, or adversarial attack is not a product - it is a liability.

Most student projects either call a pretrained detector and report accuracy, or
build a toy model and never stress-test it. This project does neither. It asks
the engineering question that matters in production:

If you build an SSD from scratch and compare it honestly against the best
off-the-shelf detector on identical data, under identical adverse conditions,
what do you actually learn about the build-vs-buy tradeoff?

---

## What This Project Does

### Detector 1 - SSD from Scratch (PyTorch)

Every component of the Single Shot Detector is hand-implemented, not imported:

- Default (anchor) boxes with scale and aspect ratio chosen from EDA
- IoU matching between anchors and ground-truth boxes
- MultiBox loss with hard-negative mining
- Box offset decoding
- Non-Maximum Suppression (NMS)

The backbone is a pretrained VGG16, exactly as the original SSD paper uses.
Building from scratch proves understanding of every stage of the detection pipeline.

### Detector 2 - YOLOv8 (Ultralytics)

The anchor-free production-grade detector fine-tuned on identical data as the
modern benchmark. Used to answer honestly: how much does hand-building cost
relative to the state of the art?

### Head-to-Head Comparison

Both detectors evaluated on three deployment-relevant axes:

| Metric | SSD (from scratch) | YOLOv8 |
|---|---|---|
| mAP@50 | - | - |
| FPS | - | - |
| Parameters | - | - |

### Robustness Stress-Test

mAP measured under four simulated adverse driving conditions:

- Low light
- Motion blur
- Fog
- Sensor noise

Because a sign detector that only works in clear daylight is unsafe.

### Adversarial Robustness

Two attack types evaluated:

- Physical-world attack: sticker occlusion
- Digital attack: FGSM (Fast Gradient Sign Method)

Traffic signs are the textbook real-world adversarial target - this reframes
the project as a safety-and-security study, not just a benchmark.

### Second Deliverable - 43-Class Classifier

A full classifier on the same GTSRB data, evaluated on the held-out 12,630-image
test set with confusion matrix, per-class metrics, and error analysis.

---

## Dataset

- Source: GTSRB (German Traffic Sign Recognition Benchmark)
- Classes: 43 traffic sign categories
- Format: one cropped sign per image with ROI box in Train.csv / Test.csv
- Preprocessing: ROIs converted to normalized YOLO format (class cx cy w h)
- Test set: 12,630 held-out images for final evaluation
- Note: Dataset is publicly available; not included in this repository

---

## Tech Stack

Python - PyTorch - TorchVision - Ultralytics (YOLOv8) - OpenCV -
scikit-learn - NumPy - pandas - Matplotlib - Seaborn - Streamlit - Hugging Face Spaces

---

## Project Structure

```
PRAICP-1002-Traffic-Sign-Detection/
├── PRAICP-1002-Traffic-Sign-Detection.ipynb  # full notebook
├── app.py                                    # Streamlit demo
├── requirements.txt                          # dependencies
├── README.md                                 # this file
├── ssd_traffic.pth                           # SSD weights (state_dict)
├── yolov8_traffic.pt                         # YOLOv8 fine-tuned weights
└── config.json                               # anchor settings for decoding
```
---

## Architecture

SSD Pipeline (from scratch)

Raw image
        |
        v
VGG16 backbone (pretrained)
        |
        v
Two prediction scales
        |
        v
Anchor boxes (IoU matched to ground truth)
        |
        v
MultiBox loss + hard-negative mining
        |
        v
Box offset decoding + NMS
        |
        v
Final detections with class + confidence

YOLOv8 Pipeline

Raw image
        |
        v
Ultralytics anchor-free backbone
        |
        v
Fine-tuned on GTSRB
        |
        v
Final detections with class + confidence

---

## Deployment

### Hugging Face Spaces (Streamlit)

The app loads both detectors and runs them side by side on an uploaded image.
An adverse-condition selector (low light, blur, fog, sensor noise) lets you
watch each detector degrade in real time.

Weights are loaded via state_dict (SSD) and Ultralytics load (YOLOv8) -
both patterns are version-robust.

### Run Locally

pip install -r requirements.txt
streamlit run app.py

Place ssd_traffic.pth, yolov8_traffic.pt, and config.json in the same
directory as app.py before running.

---

## Distinctive Contributions

1. SSD built almost entirely from scratch.
Every meaningful component - anchors, IoU matching, MultiBox loss, NMS - is
hand-implemented in PyTorch. This is not a wrapper around a library; it is
a ground-up implementation that proves architectural understanding.

2. Honest head-to-head benchmark.
Both detectors train and evaluate on identical data. The comparison is not
"our method vs a weak baseline" - it is a fair build-vs-buy study with
production relevance.

3. Robustness and adversarial testing.
Most detection projects report clean-data mAP and stop. This one measures
degradation under adverse conditions and adversarial attacks, framing the
work as a safety study. Traffic signs are the canonical real-world adversarial
target (sticker attacks on stop signs have been demonstrated in the wild).

4. Anchor design from EDA.
Anchor box scale and aspect ratio were chosen by analysing the actual
distribution of bounding box shapes in the training data - not copied from
a paper. This is the correct engineering process.

---

## Honest Limitations

- GTSRB has one tightly-cropped sign per image, so this is
  localization-plus-classification rather than busy multi-sign street-scene
  detection. The full multi-object extension (GTSDB, Mapillary) is noted
  as future work.
- The from-scratch SSD uses two scales and four anchors - deliberately compact
  for teaching - so it does not match YOLOv8's refined anchor-free design.
- Adverse conditions are simulated transforms, not real adverse-weather captures.
- Feature map grid sizes are derived dynamically from a real forward pass,
  not hardcoded - a robustness decision documented in the notebook.

---

## Future Work

- Train on GTSDB or Mapillary for real multi-sign street-scene detection.
- Add more SSD prediction scales to close the gap with YOLOv8 on small signs.
- Replace simulated adverse conditions with real adverse-weather datasets.
- Extend adversarial evaluation to patch attacks and black-box threat models.

---

## About

Built as part of the DataMites AI Engineer certification (PTID-AIE-MAY-26-11194),
Project Code PRAICP-1002.

**Harshitha Pethuraj**
- GitHub: https://github.com/HarshithaPethuraj
- LinkedIn: https://www.linkedin.com/in/harshitha-pethuraj-13738129b/
- HF Spaces: https://huggingface.co/spaces/harshithapethuraj
