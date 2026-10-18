#!/usr/bin/env python3
"""Extract sample frames with good detections from demo."""
import sys
from pathlib import Path
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]
from ultralytics import YOLO
import cv2

VIDEO = Path(__file__).parent.parent / "assets" / "demo" / "demo.avi"
MODEL = Path(__file__).parent.parent / "assets" / "armor_pose_best.pt"
OUT_DIR = Path(__file__).parent.parent / "assets" / "demo"

model = YOLO(str(MODEL))
cap = cv2.VideoCapture(str(VIDEO))

CLASS_NAMES = ["B1","B2","B3","B4","B5","BO","BS","R1","R2","R3","R4","R5","RO","RS"]
saved = 0
target_samples = 6  # save up to 6 good frames
frame_idx = 0

while saved < target_samples:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, verbose=False)
    r = results[0]
    
    if r.boxes is not None and len(r.boxes) > 0:
        # Pick frames with 2+ detections for more interesting view
        if len(r.boxes) >= 2 or (len(r.boxes) >= 1 and frame_idx % 50 < 5):
            annotated = r.plot()
            cv2.putText(annotated, f"Frame {frame_idx}  Dets: {len(r.boxes)}",
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            out_path = OUT_DIR / f"sample_{frame_idx}.jpg"
            cv2.imwrite(str(out_path), annotated)
            saved += 1
            print(f"  Sample {saved}: frame {frame_idx}, {len(r.boxes)} detections → {out_path.name}")
    
    frame_idx += 1

cap.release()
print(f"\nSaved {saved} sample frames to {OUT_DIR}/")
