"""Compare new vs old YOLO-Pose checkpoints on val set."""
import sys
sys.path = [p for p in sys.path if 'hermes' not in p.lower()]
from multiprocessing import freeze_support
from ultralytics import YOLO
from pathlib import Path

VAL_DATA = 'E:/Desktop/dev/sp_vision_25/data/dataset/armor.yaml'

CHECKPOINTS = {
    'NEW (ours, 29ep yolo11n-pose)': Path('E:/Desktop/dev/sp_vision_25/runs/train/armor_pose-2/weights/best.pt'),
    'OLD (F:日常留痕)': Path('F:/日常留痕/train/weights/best.pt'),
    'OLD (armor_pose_50ep)': Path('F:/workbuddy/rm-aiming-sim/runs/pose/runs/train/armor_pose_50ep/weights/best.pt'),
    'OLD (bench_640_b16)': Path('F:/workbuddy/rm-aiming-sim/runs/pose/runs/pose/bench_640_b16/weights/best.pt'),
    'OLD (armor_pose_ft)': Path('F:/workbuddy/rm-aiming-sim/runs/pose/runs/train/armor_pose_ft/weights/best.pt'),
}

if __name__ == '__main__':
    freeze_support()
    
    for name, ckpt_path in CHECKPOINTS.items():
        if not ckpt_path.exists():
            print(f"\n{'='*60}")
            print(f"{name}: ❌ NOT FOUND at {ckpt_path}")
            continue
        
        sz = ckpt_path.stat().st_size / 1024**2
        print(f"\n{'='*60}")
        print(f"{name}")
        print(f"  Path: {ckpt_path}")
        print(f"  Size: {sz:.1f} MB")
        
        try:
            model = YOLO(str(ckpt_path))
            
            results = model.val(
                data=VAL_DATA,
                batch=64,
                imgsz=640,
                device=0,
                verbose=False,
                plots=False,
            )
            
            # Extract metrics
            rd = results.results_dict if hasattr(results, 'results_dict') else {}
            box_map50 = rd.get('metrics/mAP50(B)', 0)
            box_map50_95 = rd.get('metrics/mAP50-95(B)', 0)
            pose_map50 = rd.get('metrics/mAP50(P)', 0)
            pose_map50_95 = rd.get('metrics/mAP50-95(P)', 0)
            
            print(f"  Box mAP50:    {box_map50*100:.2f}%")
            print(f"  Box mAP50-95: {box_map50_95*100:.2f}%")
            print(f"  Pose mAP50:   {pose_map50*100:.2f}%")
            print(f"  Pose mAP50-95:{pose_map50_95*100:.2f}%")
        except Exception as e:
            print(f"  ERROR: {e}")
