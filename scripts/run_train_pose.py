"""Train YOLO11-Pose on RM Armor Dataset."""
import sys
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]

from multiprocessing import freeze_support
from ultralytics import YOLO

if __name__ == '__main__':
    freeze_support()

    model = YOLO('yolo11n-pose.pt')

    results = model.train(
        data='E:/Desktop/dev/sp_vision_25/data/dataset/armor.yaml',
        epochs=300,
        batch=64,
        imgsz=640,
        device=0,
        optimizer='AdamW',
        cos_lr=True,
        warmup_epochs=3,
        patience=5,
        close_mosaic=10,
        val=True,
        plots=True,
        cache=False,
        workers=0,       # workers=0 禁止多进程预加载，避免吃 RAM
        project='E:/Desktop/dev/sp_vision_25/runs/train',
        name='armor_pose',
    )

    print("DONE", results)
