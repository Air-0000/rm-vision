#!/usr/bin/env bash
# ============================================================================
# @file setup_jetson.sh
# @brief Jetson Orin (JetPack 6.x, Ubuntu 22.04 ARM64) 一键环境配置脚本
# @details
#   安装 rm_infantry_aim 项目在 Jetson 上编译运行所需的全部依赖。
#   - 编译器：g++-11 / cmake
#   - 系统库：OpenCV, Eigen3, fmt, spdlog, yaml-cpp, nlohmann-json
#   - 串口：wjwwood/serial (项目中已有源码)
#   - Jetson 原生：CUDA, TensorRT (via JetPack)
# ============================================================================
#   用法：
#     chmod +x scripts/setup_jetson.sh
#     sudo ./scripts/setup_jetson.sh
# ============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

# ============================================================
# 检查架构
# ============================================================
ARCH=$(uname -m)
if [[ "$ARCH" != "aarch64" ]]; then
    error "此脚本仅适用于 Jetson (aarch64/ARM64)，当前架构: $ARCH"
    exit 1
fi

info "检测到 Jetson aarch64 架构 ✓"

# ============================================================
# Phase 0 — 更新系统 + 基础工具
# ============================================================
info "========== Phase 0: 系统更新 + 基础工具 =========="
apt update
apt upgrade -y
apt install -y --no-install-recommends \
    build-essential \
    g++-11 \
    cmake \
    ninja-build \
    git \
    curl \
    wget \
    pkg-config \
    python3-pip \
    python3-dev \
    ccache

# 设置默认 g++ 版本
update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-11 110 \
    --slave /usr/bin/g++ g++ /usr/bin/g++-11
info "g++-11 已设为默认 ✓"

# ============================================================
# Phase 1 — apt 系统库
# ============================================================
info "========== Phase 1: apt 系统依赖 =========="
# 编译运行所需的系统库（OpenCV / Eigen / fmt / spdlog / yaml-cpp / nlohmann-json / 串口 / USB / 相机）
apt install -y --no-install-recommends \
    libeigen3-dev \
    libfmt-dev \
    libspdlog-dev \
    libyaml-cpp-dev \
    nlohmann-json3-dev \
    libusb-1.0-0-dev \
    v4l-utils \
    libv4l-dev \
    libudev-dev \
    libopencv-dev \
    python3-opencv \
    libgoogle-glog-dev \
    libgflags-dev \
    libatlas-base-dev

info "系统库安装完成 ✓"

# ============================================================
# Phase 2 — 验证 JetPack 组件
# ============================================================
info "========== Phase 2: 验证 JetPack 组件 =========="

# CUDA (JetPack 自带)
if command -v nvcc &>/dev/null; then
    info "CUDA: $(nvcc --version | tail -1)"
else
    warn "nvcc 未找到，检查 /usr/local/cuda/bin/nvcc"
    if [[ -f /usr/local/cuda/bin/nvcc ]]; then
        export PATH=/usr/local/cuda/bin:$PATH
        info "CUDA: $(nvcc --version | tail -1)"
    else
        error "CUDA 未安装！请先安装 JetPack (sudo apt install nvidia-jetpack)"
        exit 1
    fi
fi

# TensorRT (JetPack 自带)
if dpkg -l | grep -q tensorrt; then
    TRT_VERSION=$(dpkg -l | grep "libnvinfer" | head -1 | awk '{print $3}')
    info "TensorRT: $TRT_VERSION"
else
    warn "TensorRT 未检测到，尝试安装 JetPack TensorRT 组件..."
    apt install -y --no-install-recommends \
        libnvinfer-dev \
        libnvinfer-plugin-dev \
        libnvonnxparsers-dev \
        libnvparsers-dev \
        tensorrt-dev \
        python3-libnvinfer
fi

# OpenCV
if pkg-config --modversion opencv4 &>/dev/null; then
    info "OpenCV: $(pkg-config --modversion opencv4)"
else
    warn "OpenCV 未在 pkg-config 中，检查 /usr/lib/aarch64-linux-gnu/cmake/opencv4"
    if [[ -d /usr/lib/aarch64-linux-gnu/cmake/opencv4 ]]; then
        info "OpenCV 头文件存在 ✓"
    else
        warn "OpenCV dev 未安装，尝试 apt"
        apt install -y libopencv-dev
    fi
fi

# ============================================================
# Phase 3 — pip 工具
# ============================================================
info "========== Phase 3: Python 工具 =========="
pip3 install --upgrade pip
pip3 install --user numpy onnx

# ============================================================
# 验证所有依赖
# ============================================================
info "========== 验证所有依赖 =========="

echo ""
echo "编译器:"
g++ --version | head -1
cmake --version | head -1

echo ""
echo "关键系统库 (pkg-config):"
for pkg in eigen3 fmt spdlog yaml-cpp nlohmann_json opencv4; do
    if pkg-config --exists "$pkg" 2>/dev/null; then
        echo "  ✓ $pkg: $(pkg-config --modversion "$pkg")"
    else
        echo "  ✗ $pkg: 未找到"
    fi
done

echo ""
echo "CUDA / TensorRT:"
nvcc --version | tail -1
if [[ -f /usr/include/aarch64-linux-gnu/NvInfer.h ]]; then
    NVINFER_VER=$(grep "#define NV_TENSORRT_MAJOR" /usr/include/aarch64-linux-gnu/NvInfer.h | awk '{print $3}')
    echo "  ✓ TensorRT 版本: ${NVINFER_VER}"
elif [[ -f /usr/include/x86_64-linux-gnu/NvInfer.h ]]; then
    NVINFER_VER=$(grep "#define NV_TENSORRT_MAJOR" /usr/include/x86_64-linux-gnu/NvInfer.h | awk '{print $3}')
    echo "  ✓ TensorRT 版本: ${NVINFER_VER}"
else
    echo "  ✗ TensorRT NvInfer.h 未找到"
fi

echo ""
echo "串口:"
if [[ -d /usr/include/serial ]]; then
    echo "  ✓ wjwwood/serial: 系统已安装"
else
    echo "  - wjwwood/serial: 项目中已有源码 (io/serial/)，无需单独安装"
fi

# ============================================================
# 构建指南
# ============================================================
echo ""
info "==========================================================="
info "  依赖安装完成！"
info "==========================================================="
echo ""
echo "下一步："
echo ""
echo "  1. 构建 TensorRT engine:"
echo "     trtexec --onnx=assets/armor_pose_best.onnx \\"
echo "             --saveEngine=assets/armor_pose_best.engine \\"
echo "             --fp16"
echo ""
echo "  2. 编译项目:"
echo "     cd ~/rm_infantry_aim"
echo "     cmake -B build -DCMAKE_BUILD_TYPE=Release"
echo "     cmake --build build -j\$(nproc)"
echo ""
echo "  3. 运行:"
echo "     sudo ./build/standard configs/jetson_standard.yaml"
echo ""
echo "  也可直接一条命令全自动部署: ./scripts/deploy.sh"
echo ""
