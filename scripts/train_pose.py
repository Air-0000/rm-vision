#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_pose.py — 本项目 YOLO11-Pose 训练 + 导出（装甲板四点模型）

部署目标：Jetson Orin + STM32(串口) + 海康相机
检测后端：YOLO11-Pose（输出 bbox + 4 角点 + 9 类分数），导出 TensorRT engine 供 parse() 消费

========================================================================
关键约定（与 C++ 端锁死，勿改）：
  - 9 类：one/two/three/four/five/sentry/outpost/base/not_armor（见 data/armor_pose.yaml）
  - 关键点 A 序：0=左上 1=右上 2=右下 3=左下（顺时针），与 solver.cpp 3D 点一致
  - kpt_shape=[4,3]
========================================================================

依赖（在训练机/Jetson 上安装）：
  pip install ultralytics torch torchvision

用法：
  # 基础训练（推荐先在小集上调通）
  python scripts/train_pose.py --data data/armor_pose.yaml --epochs 200 --imgsz 640 --batch 32

  # 从已有权重续训
  python scripts/train_pose.py --data data/armor_pose.yaml --pretrained runs/pose/train/weights/last.pt

  # 训练后导出 ONNX（再在 Jetson 上转 TRT）
  python scripts/train_pose.py --export-only runs/pose/train/weights/best.pt --export onnx

  # 直接在 Jetson 上导出 TRT engine（需 JetPack/TensorRT 环境）
  python scripts/train_pose.py --export-only runs/pose/train/weights/best.pt --export engine

重要：
  - 默认模型 yolo11n-pose.pt（Ultralytics 官方 pose 预训练）。不要用 yolo11n.pt（那是 detect 版，无关键点）。
  - 训练图片分辨率 imgsz 务必与 deploy 时 parse() 的 input_w_/input_h_ 一致（默认 640）。
  - TRT engine 与 GPU 架构绑定，必须在【目标 Jetson】上构建，不能跨机器复用。
"""

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser():
    ap = argparse.ArgumentParser(description="YOLO11-Pose 装甲板四点模型 训练/导出")
    ap.add_argument("--data", default="data/armor_pose.yaml",
                   help="数据集 yaml（含 kpt_shape=[4,3]，9 类）")
    ap.add_argument("--model", default="yolo11n-pose.pt",
                   help="起始模型（官方 pose 预训练）")
    ap.add_argument("--pretrained", default=None,
                   help="续训权重（.pt），优先级高于 --model")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32,
                   help="Jetson 训练请调小（如 16/8），防止 OOM")
    ap.add_argument("--device", default="0", help="cuda 设备，CPU 用 'cpu'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="rm_armor_pose", help="输出实验名")
    ap.add_argument("--project", default="runs/pose", help="输出根目录")
    ap.add_argument("--cache", action="store_true",
                   help="缓存图片到内存/磁盘加速训练（大集建议开启）")

    # 仅导出模式
    ap.add_argument("--export-only", default=None,
                   help="只导出：传入训练好的 .pt 权重路径")
    ap.add_argument("--export", choices=["onnx", "engine", "both"], default="onnx",
                   help="导出格式；engine 需在 Jetson(TensorRT) 环境")
    ap.add_argument("--export-imgsz", type=int, default=640)
    ap.add_argument("--export-name", default="armor_pose_best",
                   help="导出文件名（不含扩展名），落盘到 assets/")
    return ap


def train(args):
    from ultralytics import YOLO
    weights = args.pretrained or args.model
    print(f"[训练] 模型={weights}  数据={args.data}  imgsz={args.imgsz}  batch={args.batch}")
    model = YOLO(weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        name=args.name,
        project=args.project,
        cache=args.cache,
        # 关键：关闭左右翻转会破坏红/蓝灯条语义；上下翻转同理。
        # 但装甲板四点对水平翻转敏感（左右灯条会互换），建议保留默认增强并靠数据量覆盖。
        # 如需更稳，可传 flipud=0.0, fliplr=0.0（会牺牲一部分泛化）。
        verbose=True,
    )
    best = f"{args.project}/{args.name}/weights/best.pt"
    print(f"[完成] 最佳权重: {best}")
    return best


def export(weights, args):
    from ultralytics import YOLO
    model = YOLO(weights)
    out_dir = "assets"
    import os
    os.makedirs(out_dir, exist_ok=True)
    if args.export in ("onnx", "both"):
        print(f"[导出] ONNX -> {out_dir}/{args.export_name}.onnx")
        model.export(format="onnx", imgsz=args.export_imgsz,
                     dynamic=False, simplify=True,
                     keras=False)
        # Ultralytics 默认导出到原权重同目录，手动移动到 assets/
        _move_export(weights, out_dir, args.export_name, "onnx")
    if args.export in ("engine", "both"):
        print(f"[导出] TensorRT engine -> {out_dir}/{args.export_name}.engine")
        print("        ⚠️ 必须在目标 Jetson(JetPack+TensorRT) 上执行！")
        model.export(format="engine", imgsz=args.export_imgsz,
                     device=args.device, half=False, workspace=4)
        _move_export(weights, out_dir, args.export_name, "engine")
    print(f"[完成] 导出产物位于 {out_dir}/，训练端 config 指向 "
          f"assets/{args.export_name}.engine")


def _move_export(weights, out_dir, name, ext):
    """Ultralytics 把导出文件放在权重同目录，这里搬运到 assets/ 并重命名。"""
    import os, glob
    src_dir = os.path.dirname(os.path.abspath(weights)) or "."
    cands = glob.glob(os.path.join(src_dir, f"*.{ext}"))
    if not cands:
        cands = glob.glob(f"*.{ext}")
    if not cands:
        print(f"[警告] 未找到导出的 .{ext}，请手动确认。")
        return
    src = max(cands, key=os.path.getmtime)
    dst = os.path.join(out_dir, f"{name}.{ext}")
    os.replace(src, dst)
    print(f"         {src} -> {dst}")


def preflight_data(data_yaml):
    """训练前预检：确认 data yaml 存在、且其中 path 指向的数据集根目录可达。
    不依赖 yaml 库（避免额外安装），仅做最小文本解析。相对 path 依次尝试
    '相对 yaml 所在目录' 与 '相对当前工作目录'，二者任一存在即通过。"""
    import os
    p = Path(data_yaml)
    if not p.exists():
        sys.exit(f"[错误] 找不到 data yaml: {data_yaml}")
    root = None
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("path:") and "#" not in s.split(":", 1)[1][:1]:
            root = s.split(":", 1)[1].strip().strip('"').strip("'")
            break
    if root is None:
        print("[警告] yaml 中未找到 'path:'，交由 ultralytics 自行解析")
        return
    root_p = Path(root)
    if root_p.is_absolute():
        cands = [root_p]
    else:
        cands = [p.parent / root, Path(root)]  # 相对 yaml 目录 / 相对 CWD
    hit = [c for c in cands if c.exists()]
    if not hit:
        sys.exit(
            "[错误] 数据集 path 不存在: %s\n"
            "  已尝试:\n    %s\n"
            "  解决：① 在数据集根目录运行脚本（cd 到含 rm_armor_pose 的目录）；\n"
            "        ② 或把 yaml 里 'path:' 改成 rm_armor_pose 的绝对路径。"
            % (root, "\n    ".join(str(c) for c in cands))
        )
    print(f"[预检] 数据集根目录存在: {hit[0]}")


def main():
    args = build_parser().parse_args()

    if args.export_only:
        if not args.export_only.endswith(".pt"):
            print("[错误] --export-only 需传入 .pt 权重", file=sys.stderr)
            sys.exit(1)
        export(args.export_only, args)
        return

    preflight_data(args.data)
    best = train(args)
    # 训练完顺手导出（默认 onnx；engine 建议分开在 Jetson 跑）
    if args.export != "engine":
        export(best, args)
    else:
        print("[提示] 跳过本机 engine 导出；请在 Jetson 上运行：")
        print(f"  python scripts/train_pose.py --export-only {best} --export engine")


if __name__ == "__main__":
    main()
