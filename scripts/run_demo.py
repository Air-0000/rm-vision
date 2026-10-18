#!/usr/bin/env python3
"""Run armor pose model on demo video, save annotated output."""
import sys, time
from pathlib import Path
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]
from ultralytics import YOLO
import cv2
import numpy as np

VIDEO = Path(__file__).parent.parent / "assets" / "demo" / "demo.avi"
MODEL = Path(__file__).parent.parent / "assets" / "armor_pose_best.pt"
OUTPUT = Path(__file__).parent.parent / "assets" / "demo" / "demo_output.avi"

model = YOLO(str(MODEL))
cap = cv2.VideoCapture(str(VIDEO))
fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Video writer
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(str(OUTPUT), fourcc, fps, (w, h))

# Armor class names
CLASS_NAMES = ["B1","B2","B3","B4","B5","BO","BS","R1","R2","R3","R4","R5","RO","RS"]
COLORS = {c: (255,0,0) if c.startswith('B') else (0,0,255) for c in CLASS_NAMES}

frame_idx = 0
t0 = time.perf_counter()
while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame, verbose=False)
    r = results[0]

    # Draw frame info
    cv2.putText(frame, f"Frame {frame_idx}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f"Dets: {len(r.boxes)}", (10,65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # Draw each detection
    if r.boxes is not None and len(r.boxes) > 0:
        for i in range(len(r.boxes)):
            cls = int(r.boxes.cls[i])
            conf = float(r.boxes.conf[i])
            name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f"c{cls}"
            color = COLORS.get(name, (0,255,255))

            # Bbox
            x1, y1, x2, y2 = map(int, r.boxes.xyxy[i])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {conf:.2f}"
            cv2.putText(frame, label, (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Keypoints (4 corners: TL, TR, BR, BL)
            if r.keypoints is not None and r.keypoints.conf is not None:
                kpts = r.keypoints.xy[i].cpu().numpy()
                kpt_conf = r.keypoints.conf[i].cpu().numpy()
                for j, (kx, ky) in enumerate(kpts):
                    if kpt_conf[j] > 0.5:
                        cv2.circle(frame, (int(kx), int(ky)), 4, (0,255,0), -1)
                        # Connect corners to show armor outline
                        if j > 0:
                            px, py = map(int, kpts[j-1])
                            if kpt_conf[j-1] > 0.5:
                                cv2.line(frame, (int(kx), int(ky)), (px, py), (0,255,0), 1)
                # Connect last to first
                if kpt_conf[0] > 0.5 and kpt_conf[3] > 0.5:
                    px, py = map(int, kpts[0])
                    cv2.line(frame, (int(kx), int(ky)), (px, py), (0,255,0), 1)

    out.write(frame)
    frame_idx += 1

elapsed = time.perf_counter() - t0
cap.release()
out.release()
print(f"Done: {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps)")
print(f"Saved: {OUTPUT}")
print(f"Size: {OUTPUT.stat().st_size / 1024 / 1024:.1f} MB")
