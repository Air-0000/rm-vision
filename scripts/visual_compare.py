"""Visual comparison: Baseline vs Step2 on competition scenes."""
import sys, os, zipfile, io, random
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from multiprocessing import freeze_support
from ultralytics import YOLO

BASELINE = r"E:\Desktop\dev\sp_vision_25\runs\train\armor_pose-2\weights\best.pt"
STEP2 = r"E:\Desktop\dev\sp_vision_25\runs\train\armor_pose_pseudo-3\weights\best.pt"
CAR_ZIP = r"E:\Download\car_dataset\images000001-002499.zip"
OUT_DIR = r"E:\Desktop\dev\sp_vision_25\runs\train\comparison"

CLASS_NAMES = ['B1','B2','B3','B4','B5','BO','BS','R1','R2','R3','R4','R5','RO','RS']
COLORS = ['#00ff00','#00dd00','#00bb00','#009900','#007700',
          '#ff8800','#ff4400',
          '#ff0000','#dd0000','#bb0000','#990000','#770000',
          '#ff00ff','#cc00cc']

def draw_boxes(img, results, draw_pose=True):
    """Draw detection boxes + keypoints on image."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    if results[0].boxes is None:
        draw.text((10, 10), "No detections", fill='red')
        return
    
    boxes = results[0].boxes
    kpts = results[0].keypoints if draw_pose and results[0].keypoints is not None else None
    
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = boxes.conf[i].item()
        xyxy = boxes.xyxy[i].tolist()
        x1, y1, x2, y2 = xyxy
        
        color = COLORS[cls_id] if cls_id < len(COLORS) else '#ffffff'
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f'cls{cls_id}'
        
        # Bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, y1-14), f"{cls_name} {conf:.2f}", fill=color)
        
        # Keypoints
        if kpts is not None:
            kp_data = kpts[i].data[0]
            for j in range(min(4, len(kp_data))):
                kx, ky, vis = kp_data[j].tolist()
                if vis > 0.5:
                    r = max(3, int((x2-x1)/40))
                    draw.ellipse([kx-r, ky-r, kx+r, ky+r], fill=color)
            
            # Connect keypoints in order (TL→TR→BR→BL→TL)
            if len(kp_data) >= 4:
                pts = []
                for j in range(4):
                    kx, ky, vis = kp_data[j].tolist()
                    if vis > 0.5:
                        pts.append((kx, ky))
                if len(pts) >= 2:
                    for j in range(len(pts)):
                        draw.line([pts[j], pts[(j+1)%len(pts)]], fill=color, width=2)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print("Loading models...")
    model_base = YOLO(BASELINE)
    model_step2 = YOLO(STEP2)
    
    with zipfile.ZipFile(CAR_ZIP) as z:
        car_images = sorted([n for n in z.namelist() if n.endswith('.jpg')])
        # Pick 6 random images
        selected = random.sample(car_images, min(6, len(car_images)))
        
        for idx, img_name in enumerate(selected):
            print(f"Processing {img_name}...")
            img_data = z.read(img_name)
            pil_img = Image.open(io.BytesIO(img_data)).convert('RGB')
            ow, oh = pil_img.size
            
            # Resize to reasonable display size (keep aspect ratio)
            display_w = 640
            display_h = int(oh * display_w / ow)
            pil_img_small = pil_img.resize((display_w, display_h), Image.LANCZOS)
            
            # Run inference
            r1 = model_base(np.array(pil_img_small), imgsz=640, conf=0.25, verbose=False)
            r2 = model_step2(np.array(pil_img_small), imgsz=640, conf=0.25, verbose=False)
            
            # Create side-by-side
            canvas = Image.new('RGB', (display_w * 2 + 10, display_h + 30), (30, 30, 30))
            
            # Left: baseline
            img_l = pil_img_small.copy()
            draw_boxes(img_l, r1)
            canvas.paste(img_l, (0, 30))
            
            # Right: step2
            img_r = pil_img_small.copy()
            draw_boxes(img_r, r2)
            canvas.paste(img_r, (display_w + 10, 30))
            
            # Labels
            draw = ImageDraw.Draw(canvas)
            draw.text((5, 5), "Baseline (86.09%)", fill='#aaaaaa')
            draw.text((display_w + 15, 5), "Step 2 (88.41% + pseudo)", fill='#aaaaaa')
            
            out_path = os.path.join(OUT_DIR, f"compare_{idx+1:02d}.jpg")
            canvas.save(out_path, 'JPEG', quality=90)
            print(f"  Saved: {out_path}")

    print(f"\nDone! {len(selected)} comparison images in {OUT_DIR}")

if __name__ == '__main__':
    freeze_support()
    main()
