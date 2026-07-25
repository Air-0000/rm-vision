#!/usr/bin/env python3
"""
YOLO-Pose → ONNX → TensorRT Engine 转换脚本
==============================================
将训练好的 best.pt 导出为 ONNX 并构建 TensorRT engine，
用于 Jetson 上的 sp_vision_25 推理。

用法:
  # ① 仅导出 ONNX（Windows/Jetson 通用）
  python scripts/build_trt_engine.py runs/train/armor_pose/weights/best.pt

  # ② 导出 ONNX + 构建 engine（当前机器有 TensorRT 时）
  python scripts/build_trt_engine.py runs/train/armor_pose/weights/best.pt --trt

  # ③ 从已有 ONNX 构建 engine
  python scripts/build_trt_engine.py best.onnx --trt

  # ④ 仅打印 Jetson 上构建 engine 的命令
  python scripts/build_trt_engine.py best.onnx --trt-cmd

依赖:
  pip install ultralytics onnx onnxsim
  # TensorRT: trtexec (TensorRT CLI) 或 tensorrt Python 包

注意事项:
  ⚠ TensorRT engine 与 GPU 架构绑定!
     - Windows (RTX 506 Ti) 上 build 的 engine → 只能 RTX 5060 Ti 用
     - Jetson Orin 上 build 的 engine → 只能 Orin 用
     - 推荐流程: 训练机器导出 ONNX → 拷到 Jetson 再 build engine
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


# ============================================================
#  ONNX Export (ultralytics)
# ============================================================

def export_onnx(weights: Path, imgsz: int = 640, half: bool = True,
                simplify: bool = True, force: bool = False) -> Path:
    """
    Export YOLO11-Pose .pt → .onnx via ultralytics.

    Returns: path to generated .onnx file.
    """
    onnx_path = weights.with_suffix(".onnx")
    if onnx_path.exists() and not force:
        print(f"[SKIP] ONNX already exists: {onnx_path}")
        return onnx_path

    print(f"[ONNX] Exporting {weights.name} → {onnx_path.name} ...")
    from ultralytics import YOLO
    model = YOLO(str(weights))

    # Pose 模型注意: ultralytics 自动处理 kpt_shape 输出
    export_kwargs = dict(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        dynamic=False,
        half=half,
        simplify=simplify,
    )
    result_path = model.export(**export_kwargs)
    result_path = Path(result_path)

    if not result_path.exists():
        print(f"[ERROR] ONNX export failed — {result_path} not found")
        sys.exit(1)

    size_mb = result_path.stat().st_size / 1024 / 1024
    print(f"[ONNX] OK → {result_path} ({size_mb:.1f} MB)")
    return result_path


# ============================================================
#  TensorRT Engine (via trtexec)
# ============================================================

def find_trtexec() -> str | None:
    """Find trtexec in PATH or common install locations."""
    # Check PATH
    if shutil.which("trtexec"):
        return "trtexec"

    # Windows: TensorRT install dirs
    common_paths = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\TensorRT\bin\trtexec.exe",
        r"C:\Program Files\NVIDIA Corporation\TensorRT\bin\trtexec.exe",
    ]
    # User's known TensorRT install
    user_trt = r"E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34"
    if os.path.isdir(user_trt):
        common_paths.insert(0, os.path.join(user_trt, "bin", "trtexec.exe"))

    for p in common_paths:
        if os.path.isfile(p):
            return p

    return None


def build_engine_trtexec(onnx_path: Path, output_path: Path,
                         precision: str = "fp16",
                         workspace_mb: int = 2048) -> Path:
    """
    Build TensorRT engine using trtexec CLI.

    Returns: path to generated .engine file.
    """
    trtexec = find_trtexec()
    if trtexec is None:
        print("[ERROR] trtexec not found in PATH or common install dirs.")
        print("  Install TensorRT or use --trt-cmd to get the command.")
        sys.exit(1)

    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={output_path}",
        f"--memPoolSize=workspace:{workspace_mb}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd.append("--int8")

    print(f"[TRT] Building engine ({precision})...")
    print(f"  Command: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    if not output_path.exists():
        print(f"[ERROR] Engine build failed — {output_path} not found")
        sys.exit(1)

    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"[TRT] OK → {output_path} ({size_mb:.1f} MB)")
    return output_path


def build_engine_python(onnx_path: Path, output_path: Path,
                        precision: str = "fp16") -> Path:
    """
    Build TensorRT engine using Python API (fallback if trtexec unavailable).

    Returns: path to generated .engine file.
    """
    try:
        import tensorrt as trt
    except ImportError:
        print("[ERROR] tensorrt Python package not installed.")
        print("  Install: pip install tensorrt")
        print("  Or use trtexec (recommended).")
        sys.exit(1)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    print(f"[TRT] Parsing {onnx_path} ...")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for err in range(parser.num_errors):
                print(f"  Parse error: {parser.get_error(err)}")
            sys.exit(1)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GB

    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[TRT] FP16: enabled")
        else:
            print("[WARN] Platform has no fast FP16, using FP32")
    elif precision == "int8":
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            print("[TRT] INT8: enabled")
        else:
            print("[WARN] Platform has no fast INT8, using FP32")

    # Static shape (batch=1, 3, H, W)
    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    input_shape = network.get_input(0).shape
    print(f"[TRT] Input: {input_name} shape={input_shape}")
    profile.set_shape(input_name, input_shape, input_shape, input_shape)
    config.add_optimization_profile(profile)

    print(f"[TRT] Building engine (this may take several minutes)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("[ERROR] Engine build returned None!")
        sys.exit(1)

    with open(output_path, "wb") as f:
        f.write(serialized)

    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"[TRT] OK → {output_path} ({size_mb:.1f} MB)")
    return output_path


# ============================================================
#  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="YOLO-Pose → ONNX → TensorRT Engine 转换",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 仅导出 ONNX
  python scripts/build_trt_engine.py runs/train/armor_pose/weights/best.pt

  # 导出 ONNX + 构建 engine（当前机器有 TensorRT）
  python scripts/build_trt_engine.py runs/train/armor_pose/weights/best.pt --trt

  # 从已有 ONNX 构建 engine
  python scripts/build_trt_engine.py best.onnx --trt

  # 打印 Jetson 上用的 trtexec 命令（不实际 build）
  python scripts/build_trt_engine.py best.onnx --trt-cmd

推荐流程:
  1. Windows 上:  python scripts/build_trt_engine.py best.pt
  2. best.onnx → 拷贝到 Jetson 的 assets/
  3. Jetson 上:  python scripts/build_trt_engine.py best.onnx --trt-cmd
  4. Jetson 上执行打印出的 trtexec 命令
        """
    )
    parser.add_argument("input", type=str,
                        help="输入: best.pt (训练权重) 或 best.onnx")
    parser.add_argument("--trt", action="store_true",
                        help="构建 TensorRT engine（当前机器必须装有 TensorRT）")
    parser.add_argument("--trt-cmd", action="store_true",
                        help="仅打印 trtexec 命令供 Jetson 使用，不实际构建")
    parser.add_argument("--precision", "-p", choices=["fp16", "fp32", "int8"],
                        default="fp16", help="推理精度 (默认: fp16)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="输入图像尺寸 (默认: 640)")
    parser.add_argument("--force", action="store_true",
                        help="强制重新导出/构建（覆盖已有文件）")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出路径 (默认: 与输入同名，自动换后缀)")
    parser.add_argument("--no-half", action="store_true",
                        help="ONNX 导出时用 FP32 而不是 FP16")
    args = parser.parse_args()

    # ── 解析输入 ──
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input not found: {input_path}")
        sys.exit(1)

    is_pt = input_path.suffix in (".pt", ".pth")
    is_onnx = input_path.suffix == ".onnx"

    if not (is_pt or is_onnx):
        print(f"[ERROR] Unsupported format: {input_path.suffix}")
        print("  Accepted: .pt (PyTorch weights) or .onnx")
        sys.exit(1)

    # ── Step 1: .pt → .onnx ──
    onnx_path = input_path
    if is_pt:
        onnx_path = export_onnx(
            input_path, imgsz=args.imgsz,
            half=not args.no_half,
            force=args.force,
        )

    # ── Step 2: .onnx → .engine ──
    if args.trt_cmd:
        # 只打印命令，不实际 build
        engine_path = Path(args.output or
                           str(onnx_path.with_suffix(".engine")))
        cmd = "trtexec "
        cmd += f"--onnx={onnx_path} "
        cmd += f"--saveEngine={engine_path} "
        cmd += f"--memPoolSize=workspace:2048 "
        if args.precision == "fp16":
            cmd += "--fp16"
        elif args.precision == "int8":
            cmd += "--int8"
        print()
        print("=" * 60)
        print("  Jetson TensorRT Engine Build Command")
        print("=" * 60)
        print()
        print(f"  1. 将 {onnx_path} 拷贝到 Jetson:")
        print(f"     scp {onnx_path} nvidia@jetson:/home/nvidia/sp_vision_25/assets/")
        print()
        print(f"  2. 在 Jetson 上执行:")
        print(f"     {cmd}")
        print()
        print(f"  3. 将生成的 {engine_path.name} 放入 sp_vision_25/assets/")
        print()
        print("=" * 60)
        return

    if args.trt:
        engine_path = Path(args.output or
                           str(onnx_path.with_suffix(".engine")))
        if engine_path.exists() and not args.force:
            size_mb = engine_path.stat().st_size / 1024 / 1024
            print(f"[SKIP] Engine already exists: {engine_path} ({size_mb:.1f} MB)")
        else:
            # 优先 trtexec, 回退 Python API
            if find_trtexec():
                build_engine_trtexec(
                    onnx_path, engine_path,
                    precision=args.precision,
                )
            else:
                print("[INFO] trtexec not found, trying Python API fallback...")
                build_engine_python(
                    onnx_path, engine_path,
                    precision=args.precision,
                )

    # ── 汇总 ──
    print()
    print("=" * 60)
    print("  转换结果")
    print("=" * 60)
    print(f"  PyTorch: {input_path}")
    if onnx_path.exists():
        print(f"  ONNX:    {onnx_path}  ({onnx_path.stat().st_size / 1024 / 1024:.1f} MB)")
    if args.trt:
        engine_path = Path(args.output or
                           str(onnx_path.with_suffix(".engine")))
        if engine_path.exists():
            print(f"  Engine:  {engine_path}  ({engine_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print()
    if args.trt and onnx_path.exists():
        print("  → 部署到 Jetson: 把 ONNX 拷过去，在 Jetson 上重新 build engine")
        print(f"     scp {onnx_path} nvidia@jetson:~/sp_vision_25/assets/")
    print("=" * 60)


if __name__ == "__main__":
    main()
