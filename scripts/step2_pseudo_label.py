"""
Step 2: Generate pseudo-labels from car_dataset using best.pt from Step 1.
Then retrain with augmented data + pseudo-labels.
"""
import sys, os, zipfile, io, gc
from pathlib import Path
import torch
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]

# Monkey-patch WIoU (same as step 1)
import ultralytics.utils.loss as UTL
import ultralytics.utils.metrics as UTM
_orig_bbox_iou = UTM.bbox_iou
def bbox_iou_wiou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, WIoU=False, eps=1e-7):
    if not WIoU: return _orig_bbox_iou(box1, box2, xywh, GIoU, DIoU, CIoU, eps)
    iou = _orig_bbox_iou(box1, box2, xywh, False, False, False, eps)
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        cx1,cy1 = x1,y1; cx2,cy2 = x2,y2
        cw = torch.max(x1+w1/2, x2+w2/2) - torch.min(x1-w1/2, x2-w2/2)
        ch = torch.max(y1+h1/2, y2+h2/2) - torch.min(y1-h1/2, y2-h2/2)
    else:
        b1_x1,b1_y1,b1_x2,b1_y2 = box1.chunk(4,-1)
        b2_x1,b2_y1,b2_x2,b2_y2 = box2.chunk(4,-1)
        cx1,cy1 = (b1_x1+b1_x2)/2, (b1_y1+b1_y2)/2
        cx2,cy2 = (b2_x1+b2_x2)/2, (b2_y1+b2_y2)/2
        cw = torch.max(b1_x2,b2_x2)-torch.min(b1_x1,b2_x1)
        ch = torch.max(b1_y2,b2_y2)-torch.min(b1_y1,b2_y1)
    c2 = cw.pow(2)+ch.pow(2)+1e-7
    rho2 = (cx1-cx2).pow(2)+(cy1-cy2).pow(2)
    return iou * torch.exp(rho2/c2)
UTM.bbox_iou = bbox_iou_wiou
def bbox_loss_fwd(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
    weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
    iou = bbox_iou_wiou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, WIoU=True)
    loss_iou = ((1.0-iou)*weight).sum()/target_scores_sum
    if self.dfl_loss:
        from ultralytics.utils.loss import bbox2dist
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max-1)
        loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask])*weight
        loss_dfl = loss_dfl.sum()/target_scores_sum
    else:
        import torch.nn.functional as F
        target_ltrb = (anchor_points-target_bboxes[:,:2])*stride
        target_ltrb[...,0::2]/=imgsz[1]; target_ltrb[...,1::2]/=imgsz[0]
        pred_dist = pred_dist*stride
        pred_dist[...,0::2]/=imgsz[1]; pred_dist[...,1::2]/=imgsz[0]
        loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1,keepdim=True)*weight
        loss_dfl = loss_dfl.sum()/target_scores_sum
    return loss_iou, loss_dfl
UTL.BboxLoss.forward = bbox_loss_fwd

from ultralytics import YOLO
from multiprocessing import freeze_support

SP_25 = Path(r"E:\Desktop\dev\sp_vision_25")
BEST_PT = SP_25 / "runs/train/armor_pose_aug-3/weights/best.pt"
CAR_ZIP = r"E:\Download\car_dataset\images000001-002499.zip"
AUG_DIR = SP_25 / "data/augmented"

CONF_THRESH = 0.7  # high confidence filter
N_CAR_IMAGES = 2500

def generate_pseudo_labels():
    """Run inference on car_dataset, save high-conf predictions."""
    print(f"Loading best.pt from Step 1: {BEST_PT}")
    model = YOLO(str(BEST_PT))
    
    pseudo_dir = AUG_DIR / "pseudo"
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    
    total_preds = 0
    n_images = 0
    
    with zipfile.ZipFile(CAR_ZIP) as z:
        car_images = sorted([n for n in z.namelist() if n.endswith('.jpg')])[:N_CAR_IMAGES]
        
        for idx, car_img_name in enumerate(car_images):
            if idx % 200 == 0:
                print(f"  {idx}/{len(car_images)}...")
                gc.collect()
            
            # Inference (PIL Image → numpy)
            import numpy as np
            from PIL import Image
            img_data = z.read(car_img_name)
            pil_img = Image.open(io.BytesIO(img_data))
            results = model(np.array(pil_img), imgsz=640, conf=CONF_THRESH, verbose=False)
            
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                continue
            
            boxes = results[0].boxes
            kpts = results[0].keypoints
            
            label_lines = []
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = boxes.conf[i].item()
                xyxy = boxes.xyxy[i].tolist()
                x1, y1, x2, y2 = xyxy
                
                # Normalized bbox (YOLO format)
                cx = (x1 + x2) / 2 / 640
                cy = (y1 + y2) / 2 / 640
                w = (x2 - x1) / 640
                h = (y2 - y1) / 640
                
                # Keypoints
                if kpts is not None:
                    kp_data = kpts[i].data[0].tolist()
                    kps = []
                    for kp in kp_data[:4]:  # 4 keypoints
                        kps.extend([kp[0]/640, kp[1]/640, 2])
                    kp_str = " ".join(f"{v:.6f}" for v in kps)
                    label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kp_str}")
            
            if label_lines:
                out_name = f"pseudo_{idx+1:06d}.txt"
                (pseudo_dir / out_name).write_text('\n'.join(label_lines))
                total_preds += len(label_lines)
                n_images += 1
    
    print(f"\n✅ Pseudo-labels: {total_preds} boxes from {n_images} images")
    return n_images, total_preds

def merge_and_retrain(n_pseudo, n_preds):
    """Merge original + augmented + pseudo-labels, retrain."""
    print(f"\n{'='*60}")
    print(f"Starting Step 2: Retrain with {n_pseudo} pseudo-labeled images ({n_preds} boxes)")
    print(f"{'='*60}")
    
    # Copy pseudo-labels into augmented dataset
    pseudo_src = AUG_DIR / "pseudo"
    lbl_dst = AUG_DIR / "labels" / "train"
    
    # Need to also get the car images into the training set
    img_dst = AUG_DIR / "images" / "train"
    
    import shutil
    with zipfile.ZipFile(CAR_ZIP) as z:
        car_images = sorted([n for n in z.namelist() if n.endswith('.jpg')])[:N_CAR_IMAGES]
        
        n_copied = 0
        for idx, car_img_name in enumerate(car_images):
            pseudo_txt = f"pseudo_{idx+1:06d}.txt"
            pseudo_fp = pseudo_src / pseudo_txt
            if pseudo_fp.exists():
                # Copy label
                shutil.copy2(str(pseudo_fp), str(lbl_dst / pseudo_txt))
                # Extract and save image
                img_data = z.read(car_img_name)
                out_img = f"pseudo_{idx+1:06d}.jpg"
                (img_dst / out_img).write_bytes(img_data)
                n_copied += 1
    
    print(f"Added {n_copied} pseudo-labeled images to training set")
    
    # Count final dataset
    n_total = len(os.listdir(img_dst))
    print(f"Final training set: {n_total} images")
    
    # Update YAML (same as before, val unchanged)
    yaml_path = AUG_DIR / "armor_aug.yaml"
    yaml_path.write_text(f"""# Augmented RM Armor Dataset (with pseudo-labels)
path: {AUG_DIR.as_posix()}
train: images/train
val: images/val

nc: 14
kpt_shape: [4, 3]
flip_idx: [0, 1, 3, 2]

names:
  0: B1
  1: B2
  2: B3
  3: B4
  4: B5
  5: BO
  6: BS
  7: R1
  8: R2
  9: R3
  10: R4
  11: R5
  12: RO
  13: RS
""")
    
    # Retrain from step 1 best.pt
    model = YOLO(str(BEST_PT))
    
    model.train(
        data=str(yaml_path),
        epochs=100,
        batch=64,
        imgsz=640,
        device=0,
        optimizer='AdamW',
        lr0=0.0003,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=2,
        momentum=0.937,
        weight_decay=0.0005,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        erasing=0.4,
        auto_augment='randaugment',
        hsv_h=0.05, hsv_s=0.8, hsv_v=0.5,
        degrees=5.0, translate=0.1, scale=0.5, shear=2.0,
        fliplr=0.5, flipud=0.1,
        close_mosaic=30, val=True, plots=True,
        cache=False, workers=0, patience=5,
        project='E:/Desktop/dev/sp_vision_25/runs/train',
        name='armor_pose_pseudo',
    )
    print("Step 2 DONE")

if __name__ == '__main__':
    freeze_support()
    n_img, n_pred = generate_pseudo_labels()
    if n_img > 0:
        merge_and_retrain(n_img, n_pred)
    else:
        print("No pseudo-labels generated. Check model quality.")
