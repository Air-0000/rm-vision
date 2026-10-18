#!/usr/bin/env bash
# ============================================================================
# @file build_engine.sh
# @brief TensorRT engine 构建脚本
# @usage  sudo ./scripts/build_engine.sh [onnx_path]
# @example
#   sudo ./scripts/build_engine.sh                        # 使用默认路径
#   sudo ./scripts/build_engine.sh assets/my_model.onnx    # 指定 ONNX 文件
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# 查找 ONNX 文件
if [ $# -ge 1 ]; then
    ONNX_PATH="$1"
else
    # 自动查找 assets/ 下的 .onnx 文件
    ONNX_PATH=$(ls "$PROJECT_DIR/assets/"*.onnx 2>/dev/null | head -1 || echo "")
fi

if [ -z "$ONNX_PATH" ]; then
    echo "[ERROR] 未找到 ONNX 文件！"
    echo "用法: sudo ./scripts/build_engine.sh [path/to/model.onnx]"
    exit 1
fi

if [ ! -f "$ONNX_PATH" ]; then
    echo "[ERROR] 文件不存在: $ONNX_PATH"
    exit 1
fi

# 输出路径（同目录，后缀 .engine）
ENGINE_PATH="${ONNX_PATH%.onnx}.engine"

echo "========================================="
echo "  TensorRT Engine 构建"
echo "========================================="
echo "  ONNX:   $ONNX_PATH"
echo "  输出:   $ENGINE_PATH"
echo "  精度:   FP16"
echo "========================================="
echo ""

# 检查 trtexec
if ! command -v trtexec &>/dev/null; then
    echo "[ERROR] trtexec 未找到！请确认 TensorRT 已安装。"
    echo "  JetPack: sudo apt install nvidia-jetpack"
    exit 1
fi

# 构建 engine
trtexec \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_PATH" \
    --fp16 \
    --memPoolSize=workspace:2048

echo ""
echo "[OK] Engine 构建完成!"
ls -lh "$ENGINE_PATH"
