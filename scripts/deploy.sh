#!/usr/bin/env bash
# ============================================================================
# @file deploy.sh
# @brief 步兵自瞄系统「傻瓜式」一键部署脚本
# @target Jetson Orin NX（达妙科技载板）/ JetPack 6.x / Ubuntu 22.04 ARM64
# ----------------------------------------------------------------------------
# 这个脚本会替你做完部署自瞄系统的一切脏活：
#   1) 检查 Jetson 上的编译/推理环境（CUDA / TensorRT / OpenCV / 各类库）
#   2) 用 ONNX 在本机（Jetson）构建 TensorRT engine（与 GPU 架构绑定，必须本机做）
#   3) 编译 C++ 工程，产出可执行文件 build/standard
#   4) 配置 STM32 C 板串口权限（udev 规则 + dialout 组）
#   5) 检查配置文件里的标定参数是否还是占位值，并提醒你标定
#
# 用法：
#   ./scripts/deploy.sh                 # 全自动：检查 → 建 engine → 编译 → 配串口
#   ./scripts/deploy.sh --check          # 只检查环境/依赖，不做任何构建
#   ./scripts/deploy.sh --engine-only    # 只构建 TensorRT engine
#   ./scripts/deploy.sh --build-only     # 只编译 C++ 工程
#   ./scripts/deploy.sh -y               # 缺依赖时自动运行 setup_jetson.sh（需 sudo）
#   ./scripts/deploy.sh --force          # 即使 engine 已存在也强制重建
#   ./scripts/deploy.sh --run            # 部署完成后直接运行自瞄程序（Ctrl+C 退出）
#   ./scripts/deploy.sh --help           # 查看帮助
#
# 注意：
#   - 真正跑自瞄程序还需要「实车标定」相机内参 + 手眼外参（见 DEPLOY.md 第九章）。
#   - engine 与 GPU 架构绑定：务必在 Jetson 上构建，PC 上建的用不了。
# ============================================================================

set -uo pipefail   # 注意：不加 -e，我们自行处理每一步的失败并给出提示

# ---------- 颜色 ----------
if [[ -t 1 ]]; then
  RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
  BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'
else
  RED=''; GREEN=''; YELLOW=''; BLUE=''; BOLD=''; NC=''
fi
info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
ok()    { echo -e "${GREEN}[ OK ]${NC} $*"; }
step()  { echo -e "\n${BLUE}${BOLD}== $* ==${NC}"; }

# ---------- 解析参数 ----------
MODE="all"
AUTO_DEPS=0
FORCE_ENGINE=0
RUN_AFTER=0
for arg in "$@"; do
  case "$arg" in
    --check)        MODE="check" ;;
    --engine-only)  MODE="engine" ;;
    --build-only)   MODE="build" ;;
    -y|--yes)       AUTO_DEPS=1 ;;
    --force)        FORCE_ENGINE=1 ;;
    --run)          RUN_AFTER=1 ;;
    --help|-h)      sed -n '2,40p' "$0"; exit 0 ;;
    *) error "未知参数: $arg （用 --help 查看用法）"; exit 1 ;;
  esac
done

# ---------- 路径 ----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR" || { error "无法进入项目目录 $PROJECT_DIR"; exit 1; }

ONNX_FILE="assets/armor_pose_best.onnx"
ENGINE_FILE="assets/armor_pose_best.engine"
CONFIG_FILE="configs/jetson_standard.yaml"

# ---------- 小工具 ----------
have_cmd() { command -v "$1" >/dev/null 2>&1; }
pkg_ver()  { pkg-config --modversion "$1" 2>/dev/null || echo "缺失"; }

MISSING_DEPS=()   # 收集缺失的关键依赖

# 检查一个命令/库是否存在；不存在则加入 MISSING_DEPS
need() {
  local label="$1"; local kind="$2"; local token="$3"
  if [[ "$kind" == "cmd" ]]; then
    if have_cmd "$token"; then ok "$label: $(command -v "$token")"; else error "$label: 未安装"; MISSING_DEPS+=("$label"); fi
  elif [[ "$kind" == "pkg" ]]; then
    if pkg-config --exists "$token" 2>/dev/null; then ok "$label: $(pkg_ver "$token")"; else error "$label: 未安装"; MISSING_DEPS+=("$label"); fi
  fi
}

# 探测并把串口设备名写回 config（仅当检测到唯一设备且与当前不一致时）
detect_serial() {
  local dev
  dev="$(ls /dev/rm_cboard 2>/dev/null | head -n1)"
  if [[ -z "$dev" ]]; then
    dev="$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | head -n1)"
  fi
  if [[ -n "$dev" ]]; then
    info "探测到串口设备: $dev"
    if grep -q "serial_port: \"$dev\"" "$CONFIG_FILE"; then
      ok "serial_port 已是 $dev，无需修改。"
    elif have_cmd python3; then
      python3 - "$CONFIG_FILE" "$dev" <<'PY'
import sys, re
p, dev = sys.argv[1], sys.argv[2]
s = open(p).read()
if re.search(r'^serial_port:\s*".*"', s, re.M):
    s2 = re.sub(r'^serial_port:\s*".*"', f'serial_port: "{dev}"', s, flags=re.M)
    open(p, "w").write(s2)
    print("serial_port ->", dev)
else:
    print("serial_port 字段未找到，跳过自动修改")
PY
      ok "已将 serial_port 改为 $dev"
    else
      sed -i "s|^serial_port:.*|serial_port: \"$dev\"|" "$CONFIG_FILE" \
        && ok "已将 serial_port 改为 $dev（sed）" \
        || warn "自动修改 serial_port 失败，请手动改 config。"
    fi
  else
    warn "未探测到串口设备（C 板没插？）。插上后重跑本脚本或手动改 $CONFIG_FILE 的 serial_port。"
  fi
}

# ============================================================================
# 步骤 0：环境自检
# ============================================================================
step "步骤 0/4 — 环境自检"
ARCH="$(uname -m)"
if [[ "$ARCH" == "aarch64" ]]; then
  info "架构: $ARCH (Jetson Orin ✓)"
elif [[ "$ARCH" == "x86_64" ]]; then
  warn "架构: $ARCH (x86_64 桌面/开发机；本工程 CMake 支持，但 engine 必须最终在 Jetson 上构建)"
else
  warn "架构: $ARCH（非典型 Jetson 架构，部署可能异常）"
fi

echo ""
info "依赖清单："
need "trtexec (TensorRT)" cmd trtexec
need "nvcc (CUDA)"        cmd nvcc
need "cmake"              cmd cmake
need "g++"                cmd g++
need "pkg-config"         cmd pkg-config
need "OpenCV"             pkg opencv4
need "Eigen3"             pkg eigen3
need "fmt"                pkg fmt
need "spdlog"             pkg spdlog
need "yaml-cpp"           pkg yaml-cpp
need "nlohmann-json"      pkg nlohmann_json

# TensorRT 开发库
if [[ -f /usr/include/aarch64-linux-gnu/NvInfer.h || -f /usr/include/NvInfer.h || -f /usr/include/x86_64-linux-gnu/NvInfer.h ]]; then
  ok "TensorRT 开发头文件: 存在"
else
  error "TensorRT 开发头文件 (NvInfer.h): 未找到"
  MISSING_DEPS+=("TensorRT-dev")
fi

echo ""
if [[ ${#MISSING_DEPS[@]} -gt 0 ]]; then
  error "缺失依赖: ${MISSING_DEPS[*]}"
  if [[ "$MODE" == "check" ]]; then
    echo ""; info "（--check 模式：仅检查，未做任何修改）"; exit 1
  fi
  if [[ "$AUTO_DEPS" -eq 1 ]]; then
    warn "自动运行 setup_jetson.sh 安装缺失依赖（需要 sudo）..."
    sudo bash "$SCRIPT_DIR/setup_jetson.sh" || { error "setup_jetson.sh 执行失败，请手动安装后重试"; exit 1; }
  else
    echo ""
    error "请先安装依赖后再部署。二选一："
    echo "   a) 自动安装:  sudo ./scripts/deploy.sh -y"
    echo "   b) 手动安装:  sudo ./scripts/setup_jetson.sh"
    echo "   详见 DEPLOY.md 第二章。"
    exit 1
  fi
else
  ok "所有关键依赖已就绪 ✓"
fi

# 只检查模式到此结束
if [[ "$MODE" == "check" ]]; then
  echo ""; info "环境检查通过，可以开始部署（运行 ./scripts/deploy.sh）。"; exit 0
fi

# ============================================================================
# 步骤 1/4：构建 TensorRT engine
# ============================================================================
if [[ "$MODE" == "all" || "$MODE" == "engine" ]]; then
  step "步骤 1/4 — 构建 TensorRT engine"
  if [[ ! -f "$ONNX_FILE" ]]; then
    error "未找到 ONNX 模型: $ONNX_FILE"
    echo "   训练导出的 YOLO11-Pose 模型 armor_pose_best.onnx 必须放在 assets/ 下才能构建 engine。"
    echo "   常见原因与解决："
    echo "     a) 你是从 GitHub clone 的，但权重默认不随仓库下载（.gitignore 忽略 *.onnx）。"
    echo "        → 若上传时没把该文件提交进 git，请用 U 盘 / scp 把它拷到 Jetson 的 assets/ 下再重跑。"
    echo "        → 已提交的情况不会出现此错误。"
    echo "     b) 只有 .pt：先转 onnx —— yolo export model=armor_pose_best.pt format=onnx imgsz=640"
    exit 1
  fi
  info "ONNX: $ONNX_FILE ($(du -h "$ONNX_FILE" | cut -f1))"

  if [[ -f "$ENGINE_FILE" && "$FORCE_ENGINE" -eq 0 ]]; then
    ok "engine 已存在，跳过构建: $ENGINE_FILE ($(du -h "$ENGINE_FILE" | cut -f1))"
    echo "   如需重建加 --force 参数。"
  else
    info "正在用 trtexec 构建 FP16 engine（首次较慢，约 1~3 分钟，请耐心等待）..."
    # 输入名 images、固定 [1,3,640,640]，无需动态 shape
    if trtexec --onnx="$ONNX_FILE" --saveEngine="$ENGINE_FILE" --fp16 2>&1 | tee /tmp/trtexec_build.log; then
      if [[ -s "$ENGINE_FILE" ]]; then
        ok "engine 构建成功: $ENGINE_FILE ($(du -h "$ENGINE_FILE" | cut -f1))"
      else
        error "engine 文件为空，构建可能失败。最后日志："; tail -n 20 /tmp/trtexec_build.log
        exit 1
      fi
    else
      error "trtexec 构建失败。常见原因：JetPack/TensorRT 版本不匹配、磁盘空间不足。"
      echo "   完整日志: /tmp/trtexec_build.log"
      exit 1
    fi
  fi
fi

# ============================================================================
# 步骤 2/4：编译 C++ 工程
# ============================================================================
if [[ "$MODE" == "all" || "$MODE" == "build" ]]; then
  step "步骤 2/4 — 编译 C++ 工程"
  info "cmake 配置 (build/) ..."
  if ! cmake -B build -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -n 5; then
    error "cmake 配置失败，请查看上方输出（多半是依赖缺失或 find_package 报错）。"
    exit 1
  fi
  info "编译中 ($(nproc) 线程) ..."
  if ! cmake --build build -j"$(nproc)" 2>&1 | tail -n 15; then
    error "编译失败。常见原因：TensorRT 头文件/库路径不对、C++17 不支持。"
    echo "   提示：确认 JetPack 已装（sudo apt install nvidia-jetpack），并重新运行 setup_jetson.sh。"
    exit 1
  fi
  if [[ -x build/standard ]]; then
    ok "编译成功: build/standard"
  else
    error "编译未见产物 build/standard，请检查上方输出。"
    exit 1
  fi
fi

# ============================================================================
# 步骤 3/4：配置 STM32 C 板串口权限
# ============================================================================
if [[ "$MODE" == "all" ]]; then
  step "步骤 3/4 — 配置串口权限 (STM32 C 板)"
  CURRENT_USER="$(whoami)"
  # 把当前用户加入 dialout，免 sudo 访问串口
  if have_cmd usermod; then
    sudo usermod -aG dialout "$CURRENT_USER" 2>/dev/null && info "已将 $CURRENT_USER 加入 dialout 组（需重新登录生效）" \
      || warn "加入 dialout 失败（可能已加入或无 sudo），可忽略，运行前 sudo 即可。"
  fi

  # udev 规则：STM32 USB 虚拟串口（VID 0483，常见 CDC ACM）映射为稳定设备名 /dev/rm_cboard
  # 注：达妙科技载板的 USB 映射可能不同，插上后用 `ls /dev/tty*` 确认实际设备名。
  UDEV_RULE='/etc/udev/rules.d/99-rm_cboard.rules'
  if [[ -w /etc/udev/rules.d ]] || have_cmd sudo; then
    sudo bash -c "cat > '$UDEV_RULE' <<'EOF'
# RM 步兵自瞄 - STM32 C 板 USB 虚拟串口权限（默认 STM32 VID=0483）
# 若你的 C 板 VID:PID 不同，用 \`lsusb\` 查到后改下面两行
SUBSYSTEM==\"tty\", ATTRS{idVendor}==\"0483\", MODE=\"0666\", SYMLINK+=\"rm_cboard\"
KERNEL==\"ttyACM*\", MODE=\"0666\"
EOF"
    sudo udevadm control --reload-rules 2>/dev/null && sudo udevadm trigger 2>/dev/null
    ok "已写入 udev 规则: $UDEV_RULE"
  else
    warn "无权限写 udev 规则，已跳过。可手动用 sudo chmod 666 /dev/ttyACM0 临时授权。"
  fi

  echo ""
  # 自动探测串口设备名并写回 config（免去手动改）；探测不到会提示手动改
  detect_serial
fi

# ============================================================================
# 步骤 4/4：标定参数检查
# ============================================================================
if [[ "$MODE" == "all" ]]; then
  step "步骤 4/4 — 标定参数检查"
  if grep -q "TODO" "$CONFIG_FILE"; then
    warn "配置文件 $CONFIG_FILE 中仍有【TODO 占位】的标定参数！"
    echo "   当前 PnP 解算会使用占位零值，结果是错误的，必须先标定："
    echo "   - camera_matrix / distort_coeffs ：相机内参（张正友棋盘格/Charuco 标定）"
    echo "   - R_camera2gimbal / t_camera2gimbal ：手眼标定（相机→云台外参）"
    echo "   - R_gimbal2imubody ：云台→IMU 安装角"
    echo "   标定方法见 DEPLOY.md 第九章。标定完成前不要上场！"
  else
    ok "配置文件中未发现 TODO 占位，标定参数似乎已填写。"
  fi
fi

# ============================================================================
# 完成
# ============================================================================
step "部署完成 ✅"
echo ""
info "运行自瞄系统："
echo "    sudo ./build/standard configs/jetson_standard.yaml"
echo ""
info "下一步建议："
echo "   1. 确认 serial_port 与真实设备名一致（见步骤 3）。"
echo "   2. 若还没标定，先做相机+手眼标定，替换 config 里的 TODO（见 DEPLOY.md 第九章）。"
echo "   3. 首次运行设 min_confidence=0.5 确认能出检测，再逐步调高到 0.8。"
echo "   4. 调试调参见 TUNING.md；完整部署流程见 DEPLOY.md。"
echo ""
info "（本脚本仅负责『环境+编译+engine+串口』；实车标定与调参需你手动完成。）"

# ============================================================================
# 可选：部署完成后直接运行（--run）
# ============================================================================
if [[ "$RUN_AFTER" -eq 1 ]]; then
  step "部署完成后直接运行自瞄程序"
  if [[ ! -x build/standard ]]; then
    error "未找到可执行文件 build/standard，无法运行。请先完成编译再 --run（或去掉 --run 重跑）。"
    exit 1
  fi
  if grep -q "TODO" "$CONFIG_FILE"; then
    warn "配置文件仍含 TODO 占位标定参数，运行后 PnP/弹道结果将不正确！"
    warn "建议先完成相机+手眼标定（见 DEPLOY.md 第九章）再真正上场。"
  fi
  info "启动命令: sudo ./build/standard $CONFIG_FILE （Ctrl+C 退出）"
  sudo ./build/standard "$CONFIG_FILE"
fi
