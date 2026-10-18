#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_dataset.py — 公开「四点 / Pose」数据集 → 本项目 YOLO11-Pose 格式转换器

========================================================================
目标格式（本项目 CODE-LOCKED 约定，勿改）：
  - 每行: class cx cy w h  x0 y0 v0  x1 y1 v1  x2 y2 v2  x3 y3 v3
  - class : 0~8（9 类，见 tasks/auto_aim/armor.hpp / data/armor_pose.yaml）
  - 关键点 A 序: 0=左上(TL) 1=右上(TR) 2=右下(BR) 3=左下(BL)（顺时针）
  - kpt_shape=[4,3]，坐标归一化(0~1)，v=visibility(2可见/1遮挡/0不可见)
  - 该顺序由 solver.cpp 的 BIG/SMALL_ARMOR_POINTS 3D 点锁死，三方必须一致。

========================================================================
支持的【源格式】（按每行字段数自动识别）：
  - reborn : 13 字段 = class + bbox(4) + 4角点(8, 无 vis)        ← Reborn RM2024 / XJTLU（实测同为 13 字段）
  - yolo8  : 17 字段 = class + bbox(4) + 4角点×3(12, 含 vis)     ← YOLOv8/v11-pose
  - yolo7  : 18 字段 = class + bbox(4) + n(1) + 4角点×3(12)      ← YOLOv7-pose（本仓库暂无此格式数据）
  - 5 字段 : class + bbox(4)（纯检测，无关键点）→ **自动跳过**，不产出空标签/空图

源关键点顺序通过 --src-kpt-order 指定（4 个角标，按源标注先后）：
  例 Reborn   : "TL BL BR TR"   (左上→左下→右下→右上)
  例 顺时针 A : "TL TR BR BL"
  ⚠️ 实测（2026-07-29，全量几何统计 83.4% 吻合）：**XJTLU 与 Reborn 均为 B 序 "TL BL BR TR"**，
     必须重排为本项目 A 序 "TL TR BR BL"（solver 锁死）。White8848 顺序待 clone 后核对。

类映射：
  - XJTLU 14 类 → 9 类：strip 颜色前缀（B/R），按 编号/类型 映射（见 XJTLU_CODE_TO_9）。
    注：XJTLU 顺序 B1..B5,BO,BS,R1..R5,RO,RS 中，BO→outpost、BS→sentry，
        与本项目 sentry(5)/outpost(6) 顺序相反，已正确处理（按"代码"而非"索引"映射）。
  - Reborn 为单类(装甲板)，无编号 → 全部映射到 one(0) 占位（仅几何预训练用，
    不建议直接用于编号训练；要编号请主力用 XJTLU）。
  - 其它：用 --src-classes 与 --class-map 自定义（例: --src-classes B1,R1 --class-map 0,0）。

仅依赖 Python 标准库，可直接在 Jetson / 训练机上运行（无需 pip install）。

用法：
  # 转换 XJTLU（14→9，B序→A序）——下载解压后执行
  #   源为 13 字段（class+bbox+4角点，无 vis），角点 B 序 "TL BL BR TR"
  python scripts/convert_dataset.py \
      --src /path/to/XJTLU_2023_Detection_ALL \
      --out /path/to/rm_armor_pose \
      --format reborn --src-kpt-order "TL BL BR TR" \
      --preset xjtlU

  # 转换 Reborn（几何预训练，全部映射到 one）
  python scripts/convert_dataset.py \
      --src /path/to/Reborn_data --out /path/to/rm_armor_pose_reborn \
      --format reborn --src-kpt-order "TL BL BR TR" --preset reborn

  # 自测（不依赖任何数据，验证重排逻辑）
  python scripts/convert_dataset.py --selftest

  # 核对某标签文件的关键点顺序（肉眼对照图片确认）
  python scripts/convert_dataset.py --verify /path/to/label.txt
"""

import argparse
import shutil
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
# 标准角标（本项目 A 序，锁死）
CORNERS = ["TL", "TR", "BR", "BL"]

# 本项目 9 类（与 armor.hpp / data/armor_pose.yaml 严格一致）
OUR_NAMES = ["one", "two", "three", "four", "five",
             "sentry", "outpost", "base", "not_armor"]
OUR_INDEX = {n: i for i, n in enumerate(OUR_NAMES)}

# XJTLU 14 类（已确认，见 data/armor/armor_kpt.yaml）
XJTLU_NAMES = ["B1", "B2", "B3", "B4", "B5", "BO", "BS",
               "R1", "R2", "R3", "R4", "R5", "RO", "RS"]

# XJTLU 编号/类型 → 本项目 9 类名称（按"代码"而非索引，规避 sentry/outpost 顺序差异）
#   B1/R1→one  ... B5/R5→five ; BO/RO→outpost ; BS/RS→sentry
XJTLU_CODE_TO_9 = {
    "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "O": "outpost", "S": "sentry",
}


# ----------------------------------------------------------------------------
# 解析源标签行
# ----------------------------------------------------------------------------
def parse_line(fields):
    """
    解析一行标签，返回 (cls, bbox[4], kpts[4][x,y], vis[4])
    按字段数自动识别 reborn(13) / yolo8(17) / yolo7(18)。
    """
    n = len(fields)
    cls = int(float(fields[0]))
    bbox = [float(x) for x in fields[1:5]]

    if n == 13:                              # reborn: class + bbox + 4pts(no vis)
        pts = [[float(fields[5 + 2 * i]), float(fields[6 + 2 * i])] for i in range(4)]
        vis = [2.0, 2.0, 2.0, 2.0]          # 无 vis 字段，默认可见
    elif n == 17:                           # yolo8/11: class + bbox + 4pts*3(vis)
        pts, vis = [], []
        for i in range(4):
            pts.append([float(fields[5 + 3 * i]), float(fields[6 + 3 * i])])
            vis.append(float(fields[7 + 3 * i]))
    elif n == 18:                           # yolo7: class + bbox + n + 4pts*3(vis)
        pts, vis = [], []
        for i in range(4):
            base = 6 + 3 * i
            pts.append([float(fields[base]), float(fields[base + 1])])
            vis.append(float(fields[base + 2]))
    else:
        raise ValueError(f"无法识别的字段数 {n}（应为 13/17/18）：{fields}")
    return cls, bbox, pts, vis


def reorder_kpts(src_pts, src_vis, src_order):
    """
    将源关键点按 src_order 重排为本项目 A 序 [TL,TR,BR,BL]。
    src_order: 源标注的 4 个角标顺序，如 ["TL","BL","BR","TR"]
    返回 (canon_pts[4][x,y], canon_vis[4])
    """
    if len(src_order) != 4:
        raise ValueError("src-kpt-order 必须含 4 个角标")
    reorder = [CORNERS.index(c) for c in src_order]   # 每个源点落到的标准槽位
    out_pts = [[0.0, 0.0] for _ in range(4)]
    out_vis = [0.0] * 4
    for j, slot in enumerate(reorder):
        out_pts[slot] = list(src_pts[j])
        out_vis[slot] = src_vis[j]
    return out_pts, out_vis


# ----------------------------------------------------------------------------
# 类映射
# ----------------------------------------------------------------------------
def map_class(cls, preset, src_names=None, class_map=None):
    """把源 class 索引映射到本项目 0~8。"""
    if preset == "xjtlU":
        name = XJTLU_NAMES[cls]
        code = name[1:]                      # 去掉颜色前缀 B/R
        target = XJTLU_CODE_TO_9[code]
        return OUR_INDEX[target]
    elif preset == "reborn":
        return OUR_INDEX["one"]              # 单类占位（几何预训练）
    elif preset == "custom":
        if src_names is None or class_map is None:
            raise ValueError("custom 预设需要 --src-classes 与 --class-map")
        name = src_names[cls]
        return class_map.get(name, OUR_INDEX["not_armor"])
    else:
        raise ValueError(f"未知 preset: {preset}")


def format_line(cls, bbox, pts, vis):
    """拼回 YOLO11-Pose 行：class cx cy w h  x0 y0 v0 ... x3 y3 v3"""
    out = [f"{cls}"]
    out += [f"{v:.6f}" for v in bbox]
    for i in range(4):
        out += [f"{pts[i][0]:.6f}", f"{pts[i][1]:.6f}", f"{int(vis[i])}"]
    return " ".join(out)


# ----------------------------------------------------------------------------
# 目录转换
# ----------------------------------------------------------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_image(labels_path, split, src_root):
    """根据 label 路径推断对应图片路径（images/<split>/<name>.<ext>）。"""
    img_dir = src_root / "images" / split
    stem = labels_path.stem
    for ext in IMG_EXTS:
        cand = img_dir / (stem + ext)
        if cand.exists():
            return cand
    return None


def convert_dir(src_root, out_root, fmt, src_order, preset, src_names, class_map, verify_only):
    src_root, out_root = Path(src_root), Path(out_root)
    label_root = src_root / "labels"
    if not label_root.exists():
        # 容许标签就在根部
        label_root = src_root
    # 判定扁平(标签直接在 labels/ 下)还是分目录(train/val/...)
    # 注意：XJTLU 解压后 labels/ 下既有无数 .txt，又有一个嵌套子目录 labels/，
    #       不能把嵌套子目录当成 split，必须优先看 labels/ 自身是否有 .txt。
    has_flat = any(label_root.glob("*.txt"))
    if has_flat:
        splits = ["."]
    elif label_root.is_dir():
        splits = [d.name for d in label_root.iterdir() if d.is_dir()]
    else:
        splits = ["."]

    converted = 0
    for split in splits:
        lab_dir = (src_root / "labels" / split) if split != "." else label_root
        if not lab_dir.exists():
            continue
        out_lab_dir = out_root / "labels" / split if split != "." else out_root / "labels"
        out_img_dir = out_root / "images" / split if split != "." else out_root / "images"
        out_lab_dir.mkdir(parents=True, exist_ok=True)
        out_img_dir.mkdir(parents=True, exist_ok=True)

        n_skip = 0
        for lab in sorted(lab_dir.glob("*.txt")):
            lines = lab.read_text(encoding="utf-8").strip().splitlines()
            out_lines = []
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                fields = ln.split()
                try:
                    cls, bbox, pts, vis = parse_line(fields)
                except ValueError:
                    n_skip += 1
                    continue
                canon_pts, canon_vis = reorder_kpts(pts, vis, src_order)
                new_cls = map_class(cls, preset, src_names, class_map)
                out_lines.append(format_line(new_cls, bbox, canon_pts, canon_vis))
            if verify_only:
                print(f"# {lab.name}")
                print("\n".join(out_lines))
                continue
            if not out_lines:
                # 该图没有任何有效四角标注（如纯 5 字段检测标签）→ 跳过，不产出空标签/空图
                continue
            (out_lab_dir / lab.name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")

            # 复制对应图片
            img = find_image(lab, split, src_root)
            if img is not None:
                shutil.copy2(img, out_img_dir / img.name)
            converted += 1
        if n_skip:
            print(f"[提示] {lab_dir}: 跳过 {n_skip} 行无关键点(5字段纯检测)标签")
    if not verify_only:
        print(f"[完成] 已转换 {converted} 个标签 → {out_root}")


# ----------------------------------------------------------------------------
# 自测（不依赖任何外部数据）
# ----------------------------------------------------------------------------
def selftest():
    print("=== 自测：Reborn B 序 → 本项目 A 序 ===")
    # Reborn 一行：class=0, bbox=0.5 0.5 0.2 0.3,
    #   角点 B 序 [TL,BL,BR,TR]: (0.4,0.3)(0.4,0.7)(0.6,0.7)(0.6,0.3)
    reborn_line = "0 0.5 0.5 0.2 0.3  0.4 0.3 0.4 0.7 0.6 0.7 0.6 0.3"
    cls, bbox, pts, vis = parse_line(reborn_line.split())
    assert len(pts) == 4 and vis == [2, 2, 2, 2], "reborn 解析失败"
    canon_pts, canon_vis = reorder_kpts(pts, vis, ["TL", "BL", "BR", "TR"])
    # 期望 A 序 [TL,TR,BR,BL]: (0.4,0.3)(0.6,0.3)(0.6,0.7)(0.4,0.7)
    assert canon_pts[0] == [0.4, 0.3], f"TL 错: {canon_pts[0]}"
    assert canon_pts[1] == [0.6, 0.3], f"TR 错: {canon_pts[1]}"
    assert canon_pts[2] == [0.6, 0.7], f"BR 错: {canon_pts[2]}"
    assert canon_pts[3] == [0.4, 0.7], f"BL 错: {canon_pts[3]}"
    out = format_line(0, bbox, canon_pts, canon_vis)
    print("  输入 :", reborn_line)
    print("  输出 :", out)
    print("  断言 : A 序 [TL(0.4,0.3), TR(0.6,0.3), BR(0.6,0.7), BL(0.4,0.7)] OK")

    print("=== 自测：XJTLU 14→9 类映射 ===")
    cases = [("B1", "one"), ("B5", "five"), ("BO", "outpost"),
             ("BS", "sentry"), ("R3", "three"), ("RS", "sentry")]
    for src, expect in cases:
        idx = XJTLU_NAMES.index(src)
        got = OUR_NAMES[map_class(idx, "xjtlU")]
        assert got == expect, f"{src}→{got} 期望 {expect}"
        print(f"  {src} -> {got}  OK")
    print("所有自测通过 ✅")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="公开四点/Pose 数据集 → 本项目 YOLO11-Pose 转换器")
    ap.add_argument("--src", help="源数据集根目录（含 images/ 与 labels/）")
    ap.add_argument("--out", help="输出目录")
    ap.add_argument("--format", default="auto",
                    choices=["auto", "reborn", "yolo8", "yolo7"],
                    help="源标签格式（auto=按字段数识别）")
    ap.add_argument("--src-kpt-order", default="TL TR BR BL",
                    help="源关键点顺序，4 个角标空格分隔，如 'TL BL BR TR'")
    ap.add_argument("--preset", default="xjtlU",
                    choices=["xjtlU", "reborn", "custom"],
                    help="类映射预设")
    ap.add_argument("--src-classes", default=",".join(XJTLU_NAMES),
                    help="custom 预设：源类名列表(逗号分隔)")
    ap.add_argument("--class-map", help="custom 预设：源类名→本项目索引(逗号分隔)")
    ap.add_argument("--verify", metavar="LABEL", help="仅解析并打印某标签文件，用于核对顺序")
    ap.add_argument("--selftest", action="store_true", help="运行内置自测")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    src_order = args.src_kpt_order.split()

    if args.verify:
        p = Path(args.verify)
        print(f"# 核对 {p}")
        for ln in p.read_text(encoding="utf-8").strip().splitlines():
            if not ln.strip():
                continue
            cls, bbox, pts, vis = parse_line(ln.split())
            canon_pts, canon_vis = reorder_kpts(pts, vis, src_order)
            print(f"  src_cls={cls} -> A序: TL{canon_pts[0]} TR{canon_pts[1]} BR{canon_pts[2]} BL{canon_pts[3]}")
        return

    if not args.src or not args.out:
        ap.error("--src 与 --out 必填（自测/核对模式除外）")

    # 仅当 format 指定非 auto 时强制校验；auto 交给 parse_line 自动判断
    convert_dir(args.src, args.out, args.format, src_order, args.preset,
                args.src_classes.split(",") if args.src_classes else None,
                dict(zip(args.src_classes.split(","),
                         [int(x) for x in args.class_map.split(",")])) if args.class_map else None,
                verify_only=False)


if __name__ == "__main__":
    main()
