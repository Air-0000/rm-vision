"""
Pre-augment: Paste Pattern armor images onto car_dataset backgrounds.
Memory-efficient: process one image at a time, lower res.
"""
import sys, os, zipfile, io, random, math, gc
from pathlib import Path
from PIL import Image, ImageEnhance

CAR_ZIP = r"E:\Download\car_dataset\images000001-002499.zip"
PATTERN_ZIP = r"E:\Download\OneDrive_1_2026-7-25\RM2025-Armor-Pattern-Public-Dataset.zip"
ORIG_DATA = Path(r"E:\Desktop\dev\sp_vision_25\data\dataset")
AUG_DIR = Path(r"E:\Desktop\dev\sp_vision_25\data\augmented")

TARGET_SIZE = (1280, 720)  # smaller = less memory
N_CAR_IMAGES = 1000        # start with 1000 (B方案)
MAX_PASTE = 3

# Pattern → XJTLU mapping
XJTLU_FROM_PATTERN = {
    'B1': 0, 'B2': 1, 'B3': 2, 'B4': 3, 'B5': 4, 'BS': 6,
    'R1': 7, 'R2': 8, 'R3': 9, 'R4': 10, 'R5': 11, 'RS': 13,
}
CLASS_WEIGHTS = {0:1,1:1,2:1,3:1,4:1,5:3,6:10,7:1,8:1,9:1,10:1,11:1,12:3,13:10}

# ========== Load pattern images ==========
print("Loading Pattern dataset...")
pattern_by_class = {}
with zipfile.ZipFile(PATTERN_ZIP) as z:
    for name in z.namelist():
        parts = name.split('/')
        if len(parts) >= 3 and parts[-1].endswith('.jpg'):
            folder = parts[1]
            if folder in XJTLU_FROM_PATTERN:
                cls_id = XJTLU_FROM_PATTERN[folder]
                data = z.read(name)
                img = Image.open(io.BytesIO(data))
                w, h = img.size
                if w >= 16 and h >= 16:
                    pattern_by_class.setdefault(cls_id, []).append({
                        'data': data, 'w': w, 'h': h
                    })
for c in sorted(pattern_by_class):
    print(f"  Class {c}: {len(pattern_by_class[c])} patterns")

# ========== Setup output dirs ==========
(AUG_DIR / 'images' / 'train').mkdir(parents=True, exist_ok=True)
(AUG_DIR / 'labels' / 'train').mkdir(parents=True, exist_ok=True)

# Link original images instead of copying (saves space)
print("\nLinking original dataset...")
for fname in os.listdir(ORIG_DATA / 'images' / 'train'):
    src = ORIG_DATA / 'images' / 'train' / fname
    dst = AUG_DIR / 'images' / 'train' / fname
    if not dst.exists():
        try:
            os.link(src, dst)
        except:
            pass  # fallback: just note the file exists

for fname in os.listdir(ORIG_DATA / 'labels' / 'train'):
    src = ORIG_DATA / 'labels' / 'train' / fname
    dst = AUG_DIR / 'labels' / 'train' / fname
    if not dst.exists():
        try:
            os.link(src, dst)
        except:
            pass

n_orig = len(os.listdir(AUG_DIR / 'images' / 'train'))
print(f"  Original images in aug dir: {n_orig}")

# Count already generated
already_done = set()
for f in os.listdir(AUG_DIR / 'images' / 'train'):
    if f.startswith('aug_'):
        already_done.add(f)
print(f"  Already augmented: {len(already_done)}")

# ========== Generate augmented images ==========
print(f"\nGenerating up to {N_CAR_IMAGES} augmented images...")

car_class_ids = [c for c in XJTLU_FROM_PATTERN.values()]
car_weights = [CLASS_WEIGHTS.get(c, 1.0) for c in car_class_ids]

with zipfile.ZipFile(CAR_ZIP) as car_zip:
    car_images = sorted([n for n in car_zip.namelist() if n.endswith('.jpg')])
    car_images = car_images[:N_CAR_IMAGES]
    
    for idx, car_img_name in enumerate(car_images):
        out_name = f"aug_{idx+1:06d}.jpg"
        if out_name in already_done:
            continue
        
        if idx % 100 == 0:
            print(f"  {idx}/{len(car_images)} ({len(already_done)} done, {len(already_done)+idx} total)...")
            gc.collect()
        
        # Load car image
        img_data = car_zip.read(car_img_name)
        car_img = Image.open(io.BytesIO(img_data))
        car_img = car_img.resize(TARGET_SIZE, Image.LANCZOS)
        tw, th = TARGET_SIZE
        
        labels = []
        n_paste = random.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
        
        for _ in range(min(n_paste, MAX_PASTE)):
            cls_id = random.choices(car_class_ids, weights=car_weights)[0]
            if cls_id not in pattern_by_class or not pattern_by_class[cls_id]:
                continue
            
            pat = random.choice(pattern_by_class[cls_id])
            pat_img = Image.open(io.BytesIO(pat['data']))
            pw, ph = pat_img.size
            
            # Scale to realistic armor size on 1280px image
            scale = random.uniform(0.03, 0.08)
            new_w = max(16, int(tw * scale))
            new_h = max(16, int(new_w * ph / pw))
            new_h = min(new_h, th // 3)
            pat_img = pat_img.resize((new_w, new_h), Image.LANCZOS)
            
            # Random rotation
            angle = random.uniform(-20, 20)
            pat_img = pat_img.rotate(angle, expand=False, fillcolor=0)
            
            # HSV jitter
            pat_img = pat_img.convert('RGB')
            if random.random() < 0.5:
                pat_img = ImageEnhance.Brightness(pat_img).enhance(random.uniform(0.6, 1.4))
            if random.random() < 0.5:
                pat_img = ImageEnhance.Contrast(pat_img).enhance(random.uniform(0.7, 1.3))
            
            # Paste position (bias to lower half = car body area)
            max_x = tw - pat_img.width
            max_y = th - pat_img.height
            if max_x < 10 or max_y < 10:
                continue
            px = random.randint(5, max(5, max_x - 5))
            py = random.randint(th // 3, max(th // 3, max_y - 5))
            
            # Paste
            car_img.paste(pat_img, (px, py))
            pat_img = None  # free memory
            
            # Label: cls cx cy w h + 4 keypoints (x,y,visibility)
            bx = (px + new_w / 2) / tw
            by = (py + new_h / 2) / th
            bw = new_w / tw
            bh = new_h / th
            x1, y1 = px / tw, py / th
            x2, y2 = (px + new_w) / tw, (py + new_h) / th
            kps = f"{x1:.6f} {y1:.6f} 2 {x2:.6f} {y1:.6f} 2 {x2:.6f} {y2:.6f} 2 {x1:.6f} {y2:.6f} 2"
            labels.append(f"{cls_id} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f} {kps}")
        
        if not labels:
            continue
        
        # Save
        car_img.save(str(AUG_DIR / 'images' / 'train' / out_name), 'JPEG', quality=85)
        (AUG_DIR / 'labels' / 'train' / out_name.replace('.jpg', '.txt')).write_text('\n'.join(labels))
        
        car_img = None  # free
        labels = None
        img_data = None
    
    print(f"\nDone! Total augmented images generated.")

# ========== Write YAML ==========
yaml_content = f"""# Augmented RM Armor Dataset (XJTLU + Car Backgrounds + Pattern Copy-Paste)
path: {AUG_DIR.as_posix()}
train: images/train
val: images/train

nc: 14
kpt_shape: [4, 3]
flip_idx: [0, 1, 3, 2]

names:
  0: B1   1: B2   2: B3   3: B4   4: B5
  5: BO   6: BS
  7: R1   8: R2   9: R3   10: R4  11: R5
  12: RO  13: RS
"""
(AUG_DIR / 'armor_aug.yaml').write_text(yaml_content)

# Count
n_total = len([f for f in os.listdir(AUG_DIR / 'images' / 'train') if f.endswith('.jpg')])
n_aug = len([f for f in os.listdir(AUG_DIR / 'images' / 'train') if f.startswith('aug_')])
print(f"\n✅ Total: {n_total} images ({n_orig} original + {n_aug} augmented)")
print(f"Config: {AUG_DIR / 'armor_aug.yaml'}")
