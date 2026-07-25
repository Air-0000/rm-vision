#!/usr/bin/env python3
"""
Standalone XJTLU zip → YOLO-Pose dataset extraction.
Replaces prepare_dataset module dependency.
"""
import shutil, sys, zipfile
from pathlib import Path

def create_dataset_structure(src_dir, dst_dir, val_split=0.2, with_keypoints=True, num_keypoints=4):
    """复制图片+标签到 data/dataset 标准 YOLO 结构"""
    import random
    random.seed(42)
    
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    
    # Scan images
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = sorted([p for p in src_dir.glob("images/**/*") if p.suffix.lower() in exts])
    print(f"  Found {len(images)} images in {src_dir / 'images'}")
    
    if len(images) == 0:
        # Try flat structure
        images = sorted([p for p in src_dir.glob("**/*") if p.suffix.lower() in exts])
        print(f"  Flat scan: found {len(images)} images")
    
    random.shuffle(images)
    n_train = int(len(images) * (1 - val_split))
    train_imgs = images[:n_train]
    val_imgs = images[n_train:]
    
    (dst_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dst_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (dst_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (dst_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
    for split_name, img_list in [("train", train_imgs), ("val", val_imgs)]:
        for img in img_list:
            # Copy image
            shutil.copy2(img, dst_dir / "images" / split_name / img.name)
            # Copy label if exists
            src_label = img.parent.parent / "labels" / (img.stem + ".txt")
            if not src_label.exists():
                src_label = img.parent / (img.stem + ".txt")
            if not src_label.exists():
                src_label = src_dir / "labels" / (img.stem + ".txt")
            if src_label.exists():
                shutil.copy2(src_label, dst_dir / "labels" / split_name / img.name.replace(img.suffix, ".txt"))
    
    print(f"  Copied: {len(train_imgs)} train + {len(val_imgs)} val")
    return len(train_imgs), len(val_imgs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", default=None)
    args = parser.parse_args()
    
    extract_dir = Path(args.src)
    if extract_dir.suffix == ".zip":
        print(f"Extracting {extract_dir}...")
        out_dir = extract_dir.parent / "xjtlu_raw"
        with zipfile.ZipFile(extract_dir) as z:
            z.extractall(out_dir)
        inner = sorted(out_dir.iterdir())[0]
        extract_dir = inner if (inner / "images").exists() else out_dir
    
    dst = Path(args.dst) if args.dst else Path(__file__).parent.parent / "data" / "dataset"
    create_dataset_structure(extract_dir, dst)
    print(f"Done → {dst}")
