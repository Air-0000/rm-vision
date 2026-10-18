# Jetson 部署阻断清单 — 逐条核查（2026-08-02 独立验证）

> **核查对象**：开发副本 `C:/Projects/rm_infantry_aim`（C++ 步兵自瞄，用户授权直接改）
> **方法**：WorkBuddy 逐一读取源码/脚本，比对原始阻断描述，给出实证结论。
> **总结论**：原 9 项阻断 BUG 在开发副本中**均已修复或已用占位/可选化方式消解**；
> 剩余阻塞仅为「模型 engine 本机构建」与「实车标定」两项**部署侧**工作（非代码 BUG）。

---

## 阻断级（🔴）

### 1. `io/camera.cpp` 无条件 include 不存在的 `mindvision/mindvision.hpp`
- **状态**：✅ 已修复
- **证据**：`io/camera.cpp` 仅 `#include "hikrobot/hikrobot.hpp"` 与 `tools/yaml.hpp`；`Camera` 工厂仅支持 `"hikrobot"`，否则抛 `Unsupported camera_name`。无 mindvision 分支/头文件残留。
- **结论**：io 库编译不再依赖不存在的头文件。

### 2. `main.cpp` 写死 CAN 版 `io::CBoard`，串口 `CBoardSerial` 孤儿类
- **状态**：✅ 已修复
- **证据**：`io/cboard.hpp` 仅定义 `io::Mode`/`io::ShootMode` 枚举并 `#include "cboard_serial.hpp"`；`io::CBoard` 类完整定义于 `io/cboard_serial.hpp`（串口实现）。`src/main.cpp:114` 使用 `io::CBoard cboard(config_path)`，走串口 `/dev/ttyACM0`。`cboard.hpp` 注释明确 "SocketCAN(CAN 总线) 后端已从步兵部署版移除"。无 `USE_SERIAL` 开关、无 `CBoardSerial` 孤儿。
- **结论**：默认链接走串口，编译/链接自洽。

### 3. `yolo_trt.cpp::parse()` 不支持 YOLO11-Pose
- **状态**：✅ 已修复
- **证据**：`tasks/auto_aim/yolos/yolo_trt.cpp::parse()`（:275 起）重写为解码 `[1,25,8400]`：box4 + 9 类分数 + 4 关键点×(x,y,vis)，A 序 `TL→TR→BR→BL`，自带 `cv::dnn::NMSBoxes`；:292 硬校验 `channels != 25` 报错退出。与 `assets/README.md` / `solver.cpp` 3D 点 / `armor.hpp` 关键点顺序三方锁死。
- **结论**：检测后端与 YOLO11-Pose 模型格式一致。

### 4. 模型文件缺失（`.gitignore` 忽略 `assets/`）
- **状态**：⚠️ 非代码 BUG，已用占位文档消解（待用户提供/训练）
- **证据**：`assets/README.md` 已建，说明 `armor_pose_best.engine` 待在 Jetson 上构建、`armor_pose_best.onnx`/`.pt` 已放入；`.engine` 与 GPU 架构绑定必须在 Jetson 本机构建。
- **结论**：代码侧无缺失引用；唯一剩余是「在 Jetson 上把 .onnx 建成 .engine」，属部署步骤而非 BUG。

---

## 关键级（🟠）

### 5. `scripts/setup_jetson.sh` apt 续行内联注释致脚本中止
- **状态**：✅ 已修复
- **证据**：`setup_jetson.sh:68` `apt install -y --no-install-recommends \` 后续为纯包名续行（`libeigen3-dev … libatlas-base-dev`），无 `# 注释` 打断续行；`set -euo pipefail` 下不会误把注释当命令执行。
- **结论**：脚本可完整执行。

### 6. `deploy.sh`/`DEPLOY.md` 引用本仓库不存在的 `camera_test`/`cboard_test`/`minimum_vision_system`
- **状态**：✅ 已修复
- **证据**：通读 `scripts/deploy.sh` 与 `DEPLOY.md`，引用目标均为本仓库现有文件（`docs/serial_protocol.md`、`scripts/calib_*.py`、`TUNING.md`、`configs/jetson_standard.yaml`）；未出现 `camera_test`/`cboard_test`/`minimum_vision_system`（那些属 `rm_vision_core`，本仓库已不依赖）。
- **结论**：部署文档自洽，无悬空引用。

### 7. `tasks/auto_aim/CMakeLists.txt` 旧式 `find_package(CUDA)` + 旧变量
- **状态**：✅ 已修复
- **证据**：`CMakeLists.txt:14-15` 注释"替代已废弃的 `find_package(CUDA)`" + `find_package(CUDAToolkit REQUIRED)`；`:42` 链接 `CUDA::cudart`（而非旧 `CUDA_LIBRARIES`）；`:23` 注释 "TinyMPC/classifier 已移除"。
- **结论**：现代 CMake CUDA 查找，新工具链链接安全。

### 8. `main.cpp` 默认 config 名 `standard3.yaml` 不存在
- **状态**：✅ 已修复
- **证据**：`src/main.cpp:81` 默认 `@config-path | configs/jetson_standard.yaml`；文件 `configs/jetson_standard.yaml` 存在于仓库。
- **结论**：无默认配置缺失问题。

---

## 完善级（🟡）

### 9. `Planner`/`QuinticPlanner`/`Classifier` 未接线
- **状态**：✅ 实质已解决（描述修正：**非"全删"，而是"移除 TinyMPC/Classifier，保留 QuinticPlanner 为可选"**）
- **证据：`CMakeLists.txt:23` 明确 "TinyMPC/classifier 已移除"；`:34` 仍编译 `planner/quintic_planner.cpp`。`src/main.cpp:130-142` 通过 `use_quintic_planner` 开关接线（默认 `false`），`Aimer::aim_point()` 注入 Quintic 参考点。**即 QuinticPlanner 已接线但默认关闭**，非部署必需路径。Classifier（独立数字分类）已移除，编号改由 YOLO11-Pose 9 类直接给出（见 `assets/README.md`）。
- **结论**：无未接线的死代码阻塞部署；QuinticPlanner 为可选平滑增强（默认直出 Aimer）。

### 10. 无离线回放入口
- **状态**：🔲 尚未实现（非部署阻塞）
- **证据**：当前仅支持实时相机 + 串口链路；无图像序列/rosbag 回放入口。
- **结论**：不影响 Jetson 部署与上场，属后续调试便利项。

---

## 剩余部署侧阻塞（非代码 BUG）
1. **在 Jetson 上构建 `armor_pose_best.engine`**（`.engine` 与 GPU 架构绑定，必须本机 `trtexec` 构建）。`deploy.sh` / `setup_jetson.sh` 已覆盖此步骤。
2. **实车标定**：`configs/jetson_standard.yaml` 中 `camera_matrix`/`distort_coeffs`/`R_camera2gimbal`/`t_camera2gimbal`/`R_gimbal2imubody` 为 `TODO` 占位，需按 `DEPLOY.md` 第七章标定。
3. （可选）离线回放调试入口。

---

## 验证方式备注
- 本核查为**源码静态审查 + 脚本/配置通读**，未在真机编译（PC 无 CUDA/Jetson）。C++ 真机编译需在 Jetson 首次运行 `deploy.sh`，按 `DEPLOY.md` 第十一章排查。
- 与 2026-07-29 工作记忆不一致处的修正：BUG 9 由"已删除"修正为"TinyMPC/Classifier 已移除，QuinticPlanner 保留为默认关闭的可选模块（已接线）"。
- 原 `C:/Projects/workplace/rm-analysis/JETSON_DEPLOY_GAPS.md` 路径已不存在，本文档在开发副本 `docs/` 下重建。
