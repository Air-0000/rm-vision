"""Train YOLO11-Pose RepVGG + WIoU variant on RM Armor Dataset."""
import sys
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]

from multiprocessing import freeze_support
from pathlib import Path
import torch
import torch.nn as nn

# ============================================================
#  1. Monkey-patch WIoU loss into BboxLoss
# ============================================================
import ultralytics.utils.loss as UTL
import ultralytics.utils.metrics as UTM

# Add WIoU computation to bbox_iou
_orig_bbox_iou = UTM.bbox_iou

def bbox_iou_wiou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = True,
    GIoU: bool = False,
    DIoU: bool = False,
    CIoU: bool = False,
    WIoU: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """bbox_iou with WIoU (Wise-IoU) support.
    
    WIoU v1: loss = 1 - IoU * exp(R²) where R² = ρ²/c²
    Gives larger gradient to medium-quality boxes, downweights easy/hard outliers.
    """
    # Use original for non-WIoU cases
    if not WIoU:
        return _orig_bbox_iou(box1, box2, xywh, GIoU, DIoU, CIoU, eps)
    
    # Compute base IoU
    iou = _orig_bbox_iou(box1, box2, xywh, False, False, False, eps)
    
    # Compute center distance ratio
    if xywh:
        x1, y1, w1, h1 = box1.chunk(4, -1)
        x2, y2, w2, h2 = box2.chunk(4, -1)
        cx1, cy1 = x1, y1
        cx2, cy2 = x2, y2
    else:
        x1, y1, x2p, y2p = box1.chunk(4, -1)
        x1b, y1b, x2b, y2b = box2.chunk(4, -1)
        cx1, cy1 = (x1 + x2p) / 2, (y1 + y2p) / 2
        cx2, cy2 = (x1b + x2b) / 2, (y1b + y2b) / 2
        w1, h1 = x2p - x1, y2p - y1
        w2, h2 = x2b - x1b, y2b - y1b
    
    # Convex box (smallest enclosing)
    if xywh:
        cw = torch.max(x1 + w1/2, x2 + w2/2) - torch.min(x1 - w1/2, x2 - w2/2)
        ch = torch.max(y1 + h1/2, y2 + h2/2) - torch.min(y1 - h1/2, y2 - h2/2)
    else:
        cw = torch.max(x2p, x2b) - torch.min(x1, x1b)
        ch = torch.max(y2p, y2b) - torch.min(y1, y1b)
    
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2)
    
    # WIoU v1: IoU * exp(rho2 / c2)
    wiou = iou * torch.exp(rho2 / c2)
    
    return wiou

# Patch bbox_iou
UTM.bbox_iou = bbox_iou_wiou

# Patch BboxLoss to use WIoU instead of CIoU
_orig_bbox_loss_forward = UTL.BboxLoss.forward

def bbox_loss_forward_wiou(
    self, pred_dist, pred_bboxes, anchor_points,
    target_bboxes, target_scores, target_scores_sum,
    fg_mask, imgsz, stride,
):
    """BboxLoss.forward with WIoU."""
    weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
    iou = bbox_iou_wiou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, WIoU=True)
    loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

    # DFL loss (unchanged)
    if self.dfl_loss:
        from ultralytics.utils.loss import bbox2dist
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
        loss_dfl = loss_dfl.sum() / target_scores_sum
    else:
        target_ltrb = bbox2dist(anchor_points, target_bboxes)
        target_ltrb = target_ltrb * stride
        target_ltrb[..., 0::2] /= imgsz[1]
        target_ltrb[..., 1::2] /= imgsz[0]
        pred_dist = pred_dist * stride
        pred_dist[..., 0::2] /= imgsz[1]
        pred_dist[..., 1::2] /= imgsz[0]
        loss_dfl = (
            F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
        )
        loss_dfl = loss_dfl.sum() / target_scores_sum

    return loss_iou, loss_dfl

UTL.BboxLoss.forward = bbox_loss_forward_wiou

# ============================================================
#  2. Import and train
# ============================================================
from ultralytics import YOLO
import torch.nn.functional as F  # needed for patched loss

CUSTOM_YAML = str(Path(__file__).parent / 'yolo11n-pose-repvgg.yaml')
DATA_YAML = 'E:/Desktop/dev/sp_vision_25/data/dataset/armor.yaml'
PROJECT = 'E:/Desktop/dev/sp_vision_25/runs/train'

if __name__ == '__main__':
    freeze_support()
    
    # Build model from custom yaml with nano scale
    model = YOLO(CUSTOM_YAML)
    
    # Summary before training
    print(f"Model: {CUSTOM_YAML}")
    
    results = model.train(
        data=DATA_YAML,
        epochs=200,
        batch=64,
        imgsz=640,
        device=0,
        
        # Optimizer
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3,
        momentum=0.937,
        weight_decay=0.0005,
        
        # Augmentation (full suite)
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        erasing=0.4,
        auto_augment='randaugment',
        hsv_h=0.05,
        hsv_s=0.8,
        hsv_v=0.5,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.1,
        
        # Training control
        close_mosaic=50,
        val=True,
        plots=True,
        cache=False,
        workers=0,
        
        # Early stopping (generous)
        patience=50,
        
        # Output
        project=PROJECT,
        name='armor_pose_repvgg',
    )
    
    print("DONE", results)
