# Helmet & Vest Detection System

This project is a **multi-camera helmet and vest detection system** built using **YOLOv8, OpenCV, PyQt5, and Python threading**.  
It detects whether workers are wearing **helmets and safety vests** in real time from **webcams or IP cameras**, and marks them as **SAFE** or **NOT SAFE**.

## Features

- Dataset Preprocessing: Filters invalid bounding boxes using IoU + NMS (datapreprocessing/iou_check.py).

- Custom YOLOv8 Training: Trains on Roboflow dataset with helmet & vest classes.

- Safety Check: Detects if each person is wearing a helmet and a vest.

- Multi-Camera Support: Supports 1 webcam + 2 IP cameras simultaneously.

- Interactive UI: PyQt5 GUI for monitoring multiple video feeds.

- Threaded Processing: Smooth frame capture and detection using threads.

- Executable Build: Packaged into a standalone .exe using PyInstaller.


## Project Structure

```
Helmet-vest-detection/
│
├── dataset/                 # Dataset from Roboflow
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
│
├── datapreprocessing/       # Preprocessing utilities
│   └── iou_check.py         # IoU filtering + NMS
│
├── train.py                 # YOLOv8 training script
├── detection.py             # Core detection backend (YOLO + OpenCV + Threads)
├── ui.py                    # PyQt5 multi-camera UI application
├── data/
│   ├── best.pt              # Trained YOLOv8 model (helmet + vest)
│   ├── yolov8n.pt           # Pretrained YOLO model
│   └── TPL_logo.jpeg        # Logo for UI
│
├── requirements.txt         # Dependencies
└── README.md                # Project documentation


```
## Environment Setup

python -m venv venv

venv\Scripts\activate

## Install Requirements

pip install -r requirements.txt

## Run

python ui_multiple_camera.py 

## Dataset
- Collected from **Roboflow** (pre-annotated dataset with `train/`, `valid/`, `test/`, and `data.yaml`).  
- Classes:
  - `0`: Vest
  - `1`: Helmet

## Data Preprocessing

python datapreprocessing/iou_check.py

- Removes overlapping bounding boxes using IoU (Intersection over Union).

- Applies Non-Max Suppression (NMS) to keep only the most confident bounding boxes.

- Filters out invalid annotations (e.g., bounding boxes that are too large or cover the entire image).

## Downloading & Using Models

**Pretrained YOLO (Person Detection)**

Ultralytics provides pretrained YOLOv8 models (yolov8n.pt, yolov8s.pt, etc.) trained on COCO dataset. These are used to detect persons in video streams.

**Custom YOLO (Helmet & Vest)**

Since helmet and vest are not part of COCO classes, a custom YOLOv8 model was trained using the Roboflow dataset. After preprocessing with iou_check.py and training for 50 epochs, the best-performing model is saved as best.pt.

**Model Outputs**

yolov8n.pt → Detects persons.

best.pt → Detects helmets and vests.

Pipeline → Combines both models to check if each detected person is wearing the required safety equipment.

## Training

Train YOLOv8 on the dataset: 
python train.py

Trained weights are saved to:

runs/detect//weights/best.pt

## Detection

Run real-time detection (backend only):

python detection.py

## PyQt5 UI

python ui_multiple_camera.py

- Inputs: Webcam (0, 1, …), IP Camera 1, IP Camera 2 (RTSP/HTTP).

- Controls: Start/Stop buttons.

- Video Feeds: Displays live detections.

- Status Labels: Shows state (Idle, Running, Stopped, Error).

## Packaging with PyInstaller

**Create Spec File**

pyi-makespec ui_multiple_camera.py --onefile --windowed --add-data "data/TPL_logo.jpeg;data"

generate a ui_multiple_camera.spec file

**Build Executable**

pyinstaller ui_multtiple_camera.spec

PyInstaller will create two folders:

build/ → Temporary build files.

dist/ → Final executable (ui.exe).

**Running the Executable**

dist/ui.exe



