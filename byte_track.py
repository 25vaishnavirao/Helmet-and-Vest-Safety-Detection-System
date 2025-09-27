import sys
import os
import time
import cv2
import numpy as np
import contextlib
import threading
from typing import Callable, Optional
from ultralytics import YOLO
import supervision as sv

# ----------------- Model Config -----------------
def resource_path(relative_path: str) -> str:
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

MODEL_PATH = resource_path("data/best.pt")
PERSON_MODEL_PATH = resource_path("data/yolov8n.pt")
CLASS_NAMES = ["vest", "helmet"]
CONFIDENCE_THRESHOLD = 0.6
ALLOWED_CLASSES = ["person", "helmet", "vest"]

def suppress_yolo_logs(model_path):
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull):
            return YOLO(model_path)

# ----------------- IoU Function -----------------
def compute_iou(box1, box2) -> float:
    x1, y1, x2, y2 = box1
    x1p, y1p, x2p, y2p = box2
    xi1, yi1 = max(x1, x1p), max(y1, y1p)
    xi2, yi2 = min(x2, x2p), min(y2, y2p)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = max(0, x2 - x1) * max(0, y2 - y1)
    a2 = max(0, x2p - x1p) * max(0, y2p - y1p)
    union = a1 + a2 - inter
    return inter / union if union else 0.0

# ----------------- Detection + Tracking -----------------
label_history = {}    # key: tracker_id, value: list of last 3 labels
counted_ids = set()   # Track IDs that are already counted

def detect_and_track(frame, person_model, hv_model, byte_tracker, box_annotator):
    global counted_ids
    results = person_model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)[0]
    mask = [int(cls) == 0 for cls in results.boxes.cls]
    person_results = results[mask]
    detections = sv.Detections.from_ultralytics(person_results)
    tracked = byte_tracker.update_with_detections(detections=detections)
    hv_results = hv_model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)[0]
    hv_dets = sv.Detections.from_ultralytics(hv_results)

    safe_count = 0
    unsafe_count = 0

    for xyxy, _, _, tracker_id in zip(tracked.xyxy, tracked.confidence, tracked.class_id, tracked.tracker_id):
        px1, py1, px2, py2 = xyxy
        pid = tracker_id

        has_helmet = has_vest = False
        head_area = [px1, py1, px2, py1 + int((py2 - py1) / 3)]
        torso_area = [px1, py1 + int((py2 - py1) / 3), px2, py2]

        for hv_xyxy, hv_cls in zip(hv_dets.xyxy, hv_dets.class_id):
            hx1, hy1, hx2, hy2 = hv_xyxy
            cls_name = hv_model.names[int(hv_cls)]
            if cls_name not in ALLOWED_CLASSES:
                continue
            if cls_name == "helmet" and compute_iou(head_area, [hx1, hy1, hx2, hy2]) > 0.15:
                has_helmet = True
            if cls_name == "vest" and compute_iou(torso_area, [hx1, hy1, hx2, hy2]) > 0.15:
                has_vest = True

        current_label = 'SAFE' if has_helmet and has_vest else 'NOT SAFE'
        if pid not in label_history:
            label_history[pid] = [current_label]
        else:
            label_history[pid].append(current_label)
            if len(label_history[pid]) > 3:
                label_history[pid].pop(0)

        label_counts = {l: label_history[pid].count(l) for l in set(label_history[pid])}
        final_label = max(label_counts, key=label_counts.get)

        # --- Count only once per person ID ---
        if pid not in counted_ids:
            if final_label == 'SAFE':
                safe_count += 1
            else:
                unsafe_count += 1
            counted_ids.add(pid)

        color = (0, 255, 0) if final_label == 'SAFE' else (0, 0, 255)
        cv2.rectangle(frame, (int(px1), int(py1)), (int(px2), int(py2)), color, 2)
        cv2.putText(frame, f"ID {pid} - {final_label}", (int(px1), int(py1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame, safe_count, unsafe_count

# ----------------- Threads -----------------
class CaptureThread(threading.Thread):
    def __init__(self, src, is_ip=False):
        super().__init__(daemon=True)
        self.src = src
        self.is_ip = is_ip
        self.running = threading.Event()
        self.running.set()
        self.cap = None
        self.latest_frame = None
        self.lock = threading.Lock()

    def run(self):
        self.cap = cv2.VideoCapture(self.src)
        if self.is_ip:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            print("Cannot open video source:", self.src)
            return
        while self.running.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self.lock:
                self.latest_frame = frame
        if self.cap:
            self.cap.release()

    def read(self):
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def stop(self):
        self.running.clear()

class ProcessingThread(threading.Thread):
    def __init__(self, capture_thread: CaptureThread, person_model, hv_model, byte_tracker,
                 frame_callback: Optional[Callable[[np.ndarray], None]] = None,
                 resize_to=(640, 480)):
        super().__init__(daemon=True)
        self.capture_thread = capture_thread
        self.person_model = person_model
        self.hv_model = hv_model
        self.byte_tracker = byte_tracker
        self.box_annotator = sv.BoxAnnotator()
        self.frame_callback = frame_callback
        self.resize_to = resize_to
        self.running = threading.Event()
        self.running.set()
        self.total_safe = 0
        self.total_unsafe = 0

    def run(self):
        while self.running.is_set():
            frame = self.capture_thread.read()
            if frame is None:
                time.sleep(0.01)
                continue
            if self.resize_to:
                frame = cv2.resize(frame, self.resize_to)
            out, safe_count, unsafe_count = detect_and_track(
                frame, self.person_model, self.hv_model,
                self.byte_tracker, self.box_annotator
            )
            self.total_safe += safe_count
            self.total_unsafe += unsafe_count
            if self.frame_callback:
                self.frame_callback(out)

    def stop(self):
        self.running.clear()

# ----------------- Orchestrator -----------------
class SafetyDetector:
    def __init__(self, model_path: str = MODEL_PATH, person_model_path: str = PERSON_MODEL_PATH):
        self.hv_model = suppress_yolo_logs(model_path)
        self.person_model = suppress_yolo_logs(person_model_path)
        self.byte_tracker = sv.ByteTrack()
        self.capture_thread: Optional[CaptureThread] = None
        self.processing_thread: Optional[ProcessingThread] = None

    def start(self, source, frame_callback: Optional[Callable[[np.ndarray], None]] = None):
        if isinstance(source, str) and source.strip() == "0":
            source = 0
        is_ip = source != 0
        self.stop()
        self.capture_thread = CaptureThread(source, is_ip=is_ip)
        self.processing_thread = ProcessingThread(
            self.capture_thread, self.person_model, self.hv_model,
            self.byte_tracker, frame_callback
        )
        self.capture_thread.start()
        self.processing_thread.start()

    def stop(self):
        if self.processing_thread:
            self.processing_thread.stop()
            self.processing_thread.join(timeout=0.5)
        if self.capture_thread:
            self.capture_thread.stop()
            self.capture_thread.join(timeout=0.5)

# ----------------- Main -----------------
if __name__ == "__main__":
    src = input("Enter 0 for webcam or RTSP/HTTP URL: ").strip()
    if src == "0":
        src = 0

    det = SafetyDetector()
    last = [None]

    def cb(frame):
        last[0] = frame

    det.start(src, frame_callback=cb)
    print("Press 'q' to quit.")

    # Fixed-size window
    cv2.namedWindow("Helmet & Vest Detection with Tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Helmet & Vest Detection with Tracking", 640, 480)

    try:
        while True:
            if last[0] is not None:
                cv2.imshow("Helmet & Vest Detection with Tracking", last[0])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            time.sleep(0.01)
    finally:
        proc_thread = det.processing_thread
        det.stop()
        cv2.destroyAllWindows()

        # ---- SESSION SUMMARY ----
        if proc_thread:
            print("\n---- SESSION SUMMARY ----")
            print("Total SAFE unique IDs    :", proc_thread.total_safe)
            print("Total NOT SAFE unique IDs:", proc_thread.total_unsafe)
