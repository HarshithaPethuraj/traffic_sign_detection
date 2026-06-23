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

# Traffic Sign Detection - SSD (from scratch) vs YOLOv8

An ADAS perception study that answers a question every autonomous-driving team faces: **build the detector, or buy the state of the art - and what does each cost in accuracy, speed, and robustness?**

This project implements a Single Shot Detector (SSD) almost entirely by hand, benchmarks it against the production-grade YOLOv8 on identical data, and stress-tests both under adverse driving conditions and adversarial attacks.

**Project code:** PRAICP-1002-TrafSignDetc
**Author:** Harshitha Pethuraj
**Dataset:** GTSRB (German Traffic Sign Recognition Benchmark), 43 classes, ROI annotations converted to YOLO format

---

## Live demo

Upload a traffic-sign image and the app runs both detectors side by side, with a selector to simulate adverse conditions (low light, blur, fog, sensor noise) so you can watch each detector degrade.

`https://huggingface.co/spaces/harshithapethuraj/traffic-sign-detection`

---

## What makes this project unique

- **SSD built from scratch (PyTorch).** Default (anchor) boxes, IoU matching, the MultiBox loss with hard-negative mining, box decoding, and Non-Maximum Suppression are all hand-implemented, not imported. The backbone is a pretrained VGG16, exactly as real SSD uses.
- **Head-to-head with YOLOv8.** Both detectors train on identical data and are compared on three deployment-relevant axes: accuracy (mAP@50), speed (FPS), and model size (parameters).
- **Robustness stress-test.** mAP is measured under simulated low light, motion blur, fog, and sensor noise - because a sign detector that only works in clear daylight is unsafe.
- **Adversarial robustness.** Both a physical-world attack (stickers / occlusion) and a digital FGSM attack are run against the detector, reframing the work as a safety-and-security study. Traffic signs are the textbook real-world adversarial target.
- **Second deliverable.** A full 43-class classifier on the same data, evaluated on the held-out 12,630-image test set with a confusion matrix, per-class metrics, and an error analysis.

---

## Repository structure

```
.
├── app.py                                  # Streamlit demo (SSD vs YOLOv8 + robustness)
├── requirements.txt
├── README.md
├── PRAICP-1002-Traffic-Sign-Detection.ipynb  # full notebook (training + analysis)
├── ssd_traffic.pth                         # trained SSD weights (state_dict)
├── yolov8_traffic.pt                        # trained YOLOv8 weights
└── config.json                             # anchor settings (so decode matches training)
```

---

## How it works

1. **Data.** GTSRB ships one cropped sign per image with an ROI box in `Train.csv` / `Test.csv`. Those ROIs are converted to normalized YOLO format (`class cx cy w h`), which both detectors consume.
2. **SSD.** A VGG16 backbone feeds two prediction scales; each location hosts anchor boxes whose scale and aspect ratio were chosen from the EDA (signs are large and near-square). The model predicts box offsets and class scores, which are decoded and filtered by NMS.
3. **YOLOv8.** The anchor-free Ultralytics model is fine-tuned on the same data as the modern benchmark.
4. **Evaluation.** mAP@50 is computed for both, alongside FPS and parameter count, then robustness and adversarial degradation curves.

---

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs `ssd_traffic.pth` and `yolov8_traffic.pt` in the same folder (saved from the notebook).

---

## Honest limitations

- GTSRB has one tightly-cropped sign per image, so this is localization-plus-classification rather than busy multi-sign street-scene detection. The full multi-object extension (GTSDB, Mapillary) is noted as future work.
- The from-scratch SSD uses two scales and four anchors - deliberately compact for teaching - so it does not match YOLOv8's refined anchor-free design.
- Adverse conditions are simulated transforms, not real adverse-weather captures.

---

## Tech stack

PyTorch, TorchVision, Ultralytics (YOLOv8), OpenCV, Streamlit, scikit-learn.
