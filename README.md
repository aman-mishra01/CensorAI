# CensorAI: Offline Image & Video Content Moderation

CensorAI is a desktop app (my MCA capstone project) that scans folders, USB drives and videos **offline** for unsafe (NSFW) content and blurs what it finds. Nothing is uploaded: the classifier and the detector both run locally on the CPU.

## How it works

1. **Classify:** a fine-tuned **MobileNetV2** model (Keras/TensorFlow) scores every image as safe or unsafe. It uses mirror test-time augmentation and EXIF-aware loading.
2. **Locate and blur:** for flagged images, a **YOLOv8** detector (NudeNet, ONNX Runtime) finds the exact regions. It runs at two scales (320 and 640) and the app applies a mosaic plus blur. If nothing is located, the whole image is blurred.
3. **Videos:** frames are sampled with OpenCV, and blurred videos are rebuilt with ffmpeg (H.264, audio kept).

## Features

- PySide6 desktop GUI: folder scan, results table with previews, region or full blur
- **USB auto-scan** when a drive is inserted (pyudev, with a `/proc/mounts` fallback)
- **Folder monitoring** for new files (watchdog)
- **Background Monitor Service** (systemd user service) with a command-line interface
- Parallel scanning with batched inference

## Model results

The classifier was retrained with soft labels (`sexy` = 0.5) and balanced safe/unsafe batches. This cut validation loss from **0.46 to 0.22**.

| Metric (full Keras model, 10,000 test images, threshold 0.55) | Value |
|---|---|
| Accuracy | 94.9% |
| Precision | 96.8% |
| Recall | 92.8% |
| ROC AUC | 0.990 |

### TFLite model in this repository

Because of GitHub's file-size limit, this repository ships the model as **TensorFlow Lite (float16)**, zipped: `safe_unsafe_model_v2.zip` contains `safe_unsafe_model_v2.tflite`. The full Keras model is 23.7 MB and the TFLite model is 4.8 MB.

I compared the two on 2,000 test images (threshold 0.55). The TFLite model gives the same safe/unsafe decision on **99.9%** of images:

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Keras (full) | 95.6% | 97.7% | 93.5% |
| TFLite float16 (this repo) | 95.5% | 97.5% | 93.4% |

The app loads `safe_unsafe_model_v2.keras` if it is present. Otherwise it uses the TFLite model.

## Tech stack

Python, TensorFlow/Keras (MobileNetV2), NudeNet YOLOv8 (ONNX Runtime), OpenCV, Pillow, NumPy, PySide6 (Qt), watchdog, pyudev, ffmpeg, systemd

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
unzip safe_unsafe_model_v2.zip         # gives safe_unsafe_model_v2.tflite
python censorai_app.py                 # GUI
python censorai_app.py --status        # background service status
python censorai_app.py --install-service --add-folder ~/Downloads
```

The model file (`safe_unsafe_model_v2.tflite`, or the full `.keras` model) must be next to `censorai_app.py`. USB detection and the background service target Linux (udev and systemd).

## Repository layout

```
censorai_app.py            the app (GUI, scanner, blur, USB/folder watchers, service)
safe_unsafe_model_v2.zip   trained MobileNetV2 classifier (TFLite float16, zipped)
training/retrain.py        fine-tuning script (soft labels, balanced sampling)
training/detect_eval.py    compares YOLO detector settings
training/blur_eval.py      checks that blurred images no longer show detectable parts
```

The training scripts expect a 5-class image dataset (drawing, hentai, neutral, porn, sexy) in `data/{train,val,test}/` or at the path set in `CENSORAI_DATA`. The dataset is not included in this repository.

Author: Aman Arun Mishra, MCA student at PES University, Bengaluru
