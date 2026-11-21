# RM-Vision · RoboMaster 机器人全栈自瞄与视觉感知系统

[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)](#32-编译构建)
[![Platform](https://img.shields.io/badge/platform-Jetson%20Orin%20%7C%20x86%20NUC-blue.svg)](#31-运行环境)
[![TensorRT](https://img.shields.io/badge/inference-TensorRT%20FP16-orange.svg)](#1-yolo11-pose-端到端姿态估计与-tensorrt-推理)
[![C++](https://img.shields.io/badge/language-C%2B%2B17-blue.svg)](#32-编译构建)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **项目来源**：本仓库基于 [同济大学 SuperPower 战队 sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25)（MIT License，Copyright (c) 2025 TongjiSuperPower）二次开发，并保留了原仓库的完整 git 历史。自瞄整体框架、“轨迹视角下的自瞄理论”与自瞄轨迹规划算法、第二节的赛场数据与演示素材均出自原战队，原版 README 见 [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)。
>
> 本仓库在原版基础上新增：YOLO11-Pose 模型与 TensorRT 推理后端、显式五次多项式规划器及其 benchmark、RK4 空气阻力弹道求解器、基于 NIS 的 EKF 过程噪声自适应调节、Jetson Orin 部署与标定脚本。

> 本仓库为 **RoboMaster 机器人全栈自瞄与视觉系统**的统一独立开源版本。
> 融合了基于 **YOLO11-Pose** 的 3D 装甲板端到端关键点姿态估计、**自适应扩展卡尔曼滤波 (Adaptive EKF)**、**显式五次多项式平滑轨迹规划**、**四阶龙格-库塔 (RK4) 空气阻力弹道模型** 与 **Jetson Orin NX / STM32 C板** 工业级实机闭环部署。

---

## 目录
- [一、核心算法亮点](#一核心算法亮点)
  - [1. 显式五次多项式平滑轨迹规划器 (Explicit Planner)](#1-显式五次多项式平滑轨迹规划器-explicit-planner)
  - [2. YOLO11-Pose 端到端姿态估计与 TensorRT 推理](#2-yolo11-pose-端到端姿态估计与-tensorrt-推理)
  - [3. 自适应扩展卡尔曼滤波 (Adaptive EKF)](#3-自适应扩展卡尔曼滤波-adaptive-ekf)
  - [4. 四阶龙格-库塔 (RK4) 空气阻力弹道模型](#4-四阶龙格-库塔-rk4-空气阻力弹道模型)
- [二、赛场实测与效果展示](#二赛场实测与效果展示)
- [三、系统架构与目录规范](#三系统架构与目录规范)
- [四、快速上手与实机部署](#四快速上手与实机部署)
  - [1. Jetson Orin 一键傻瓜式部署](#1-jetson-orin-一键傻瓜式部署)
  - [2. PC / NUC 开发机编译与测试](#2-pc--nuc-开发机编译与测试)
  - [3. 标定与硬件配置](#3-标定与硬件配置)
- [五、配套工具与文档索引](#五配套工具与文档索引)
- [六、参考文献与致谢](#六参考文献与致谢)

---

## 一、核心算法亮点

### 1. 显式五次多项式平滑轨迹规划器 (Explicit Planner)
针对移动小陀螺目标在装甲板切换时的轨迹跳变与阶跃加速度问题，同济大学 SuperPower 战队在 [sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25) 中提出了**“轨迹视角下的自瞄理论”**。

传统方案依赖分段经验逻辑或隐式二次规划（如 TinyMPC）。我们在 `tasks/auto_aim/planner/explicit_planner.hpp` 中实现了**方案二：显式五次多项式轨迹规划器**：
- **$C^2$ 连续平滑**：以装甲板切换时刻为基准，利用五次多项式连接平滑段与目标射击轨迹，保证位置、角速度与角加速度连续。
- **二分搜索最优过渡时间**：在云台电机最大加速度约束下自适应收敛最优过渡时间 $T$。
- **零外部求解器依赖**：免除二次规划库与繁琐的 QR 权重调节矩阵，实测在 0~14 rad/s 全转速区间内单次规划耗时 **< 0.05 ms**，高转速下更具确定性与抗抖动稳定性。

![规划器性能对比](figures/planner_comparison.png)

```
[Explicit Planner Benchmark] 覆盖 0 ~ 14 rad/s 全工况
Avg Latency: 0.038 ms | P95: 0.071 ms | P99: 0.098 ms | Max Acceleration Violation: 0.00%
```

---

### 2. YOLO11-Pose 端到端姿态估计与 TensorRT 推理
全面废弃传统“OpenCV 轮廓找灯条 + 灯条配对 + 独立分类小网络”的多级堆叠架构，直接采用基于 **Ultralytics YOLO11-Pose** 的端到端关键点检测与姿态回归：
- **25 通道单张量输出**：`[1, 25, 8400]`（包含 4 个边界框坐标 + 9 类装甲板置信度 + 4 关键点像素位置与可见度）。
- **A 序关键点解析**：直接由神经网络回归装甲板 4 个角点坐标，配合 PnP 算法进行 3D 位姿估计。
- **亚像素角点精修 (`refine_armor_corners`)**：在 YOLO 检测框 ROI 局部针对灯条几何对称性进行二值化与角点二次精修，削减远距离像素量化误差。
- **灯条 RGB 双色估计**：避免类别翻倍，通过装甲板灯条均值比值自适应判定红/蓝阵营。
- **TensorRT FP16/INT8 原生后端**：单帧端到端推理在 Jetson Orin NX 上稳定在 **4~6 ms**。

---

### 3. 自适应扩展卡尔曼滤波 (Adaptive EKF)
常规整车卡尔曼滤波器在固定过程噪声矩阵 $Q$ 时，面临两难困境：$Q$ 过大导致匀速跟踪时抖动剧烈；$Q$ 过小则在敌方突发急停、转向或变速小陀螺时严重脱靶。

本项目在 `tasks/auto_aim/target.cpp` 中引入基于**归一化新息平方 (Normalized Innovation Squared, NIS)** 的自适应调节机制：
- 滑动窗口（50 帧）统计观测残差与滤波协方差比值；
- 失败率 $> 40\%$ 时判定为高机动模式，动态提升 $Q$ 权重（$Q \leftarrow 2Q$），加速收敛；
- 失败率 $< 5\%$ 时判定为平稳模式，衰减 $Q$ 权重（$Q \leftarrow 0.8Q$），增强滤波平滑度；
- 配合指数移动平均 ($\alpha=0.7$) 防止矩阵跳变。

---

### 4. 四阶龙格-库塔 (RK4) 空气阻力弹道模型
在远距离（>5m）射击场景下，传统重力抛物线模型由于未考虑空气阻力，会造成显著的仰角欠补偿与脱靶。

本项目在 `tools/trajectory.cpp` 中构建了基于**四阶龙格-库塔 (RK4) 数值积分**的高阶空气阻力弹道求解器：
- 联立重力场与空气阻力非线性微分方程：$\ddot{\mathbf{x}} = -\frac{1}{2m} \rho C_d A v \dot{\mathbf{x}} + \mathbf{g}$；
- 采用二分法迭代搜索最优出膛俯仰角 pitch，收敛容差达到 $1\,\text{cm}$，15m 射程单次求解耗时 **< 0.02 ms**；
- 策略分流：$d \le 5\,\text{m}$ 走快速纯重力解析解，$d > 5\,\text{m}$ 自动启用 RK4 阻力补偿。

![弹道模型误差分析](figures/ballistic_error_analysis.png)

---

## 二、赛场实测与效果展示

> 本节的效果图、视频与国赛数据均引自同济大学 SuperPower 战队原版 README，是原版算法在 25 赛季国赛的结果，不是本仓库改动后的实测。

### 1. 轨迹跟随效果
搭载自瞄轨迹规划算法后，跟随单块装甲板时稳态角误差 $< 0.01\,\text{rad}$，小陀螺装甲板切换时具备自动提前减速与平滑衔接能力：

![轨迹跟随效果](https://github.com/user-attachments/assets/ac65ab13-bc2c-45c0-9c06-613442fc104d)

### 2. 赛场真实 MVP 数据
在 25 赛季国赛赛场上，搭载同济 SuperPower 原版算法的 3、4 号步兵最高命中率达到 **39.6%**（正常发挥不低于 30%）。在 2m 距离面对 300 血量目标，7 rad/s 旋转下击杀时间仅需 **约 8s**，14 rad/s 高速小陀螺下仅需 **约 10s**：

![国赛MVP结算数据](https://github.com/user-attachments/assets/4e17085d-3bc8-422e-b0df-b0fbe6e4c934)

### 3. 在线调试与曲线监控
支持通过 PlotJuggler 实时绘制云台 Yaw 跟踪、弹道提前量、开火窗口与角速度等曲线：

https://github.com/user-attachments/assets/606c2907-2f11-4392-b3fe-7ee4b7b6fd29

---

## 三、系统架构与目录规范

### 1. 数据流与软硬件解耦
```
[工业相机 (海康/迈德威视)] ───► 采集图像 + 时间戳 ──► YOLO11-Pose (TensorRT) ──► 2D角点/置信度
                                                                                   │
[STM32 C板 (串口/CAN)]     ───► IMU四元数 + 弹速 ──► 时间戳对齐 (SLERP)             │
                                          │                                        ▼
                                          ▼                                 PnP 位姿解算
                                   坐标变换与旋转更新                        (solver.solve)
                                          │                                        │
                                          ▼                                        ▼
                                    EKF整车运动状态 ◄─────────────────── 匈牙利数据关联匹配
                                   (Adaptive NIS)
                                          │
                                          ▼
                         瞄准与开火决策 (Aimer / Shooter)
                                          │
                        ┌─────────────────┴─────────────────┐
                        ▼                                   ▼
          显式五次多项式平滑轨迹规划              高阶 RK4 空气阻力弹道
           (Explicit Quintic Planner)            (Runge-Kutta 4th Order)
                        └─────────────────┬─────────────────┘
                                          │
                                          ▼
                               串口/CAN 指令封包下发
                                (0x03 控制帧 → STM32)
```

### 2. 代码仓库结构
```
rm-vision/
├── assets/                     # 权重文件 (armor_pose_best.onnx/.pt) 与测试素材
├── calibration/                # 相机内参、手眼标定与棋盘格采集程序
├── configs/                    # 各兵种配置文件 (jetson_standard, standard3/4, uav, sentry)
│   └── jetson_standard.yaml    # Jetson Orin 推荐主配置文件
├── data/                       # 数据集类别与关键点定义 (armor_pose.yaml)
├── docs/                       # 协议文档与研发参考
│   ├── serial_protocol.md      # 电控 STM32 串口二进制通信协议规范
│   ├── B_DATASETS_ANALYSIS.md  # 训练数据集分析与清洗指南
│   └── 项目规范.md             # 代码提交与工程规范
├── figures/                    # 算法仿真对比图与分析曲线
├── io/                         # 硬件通信抽象层
│   ├── camera.hpp/.cpp         # 工业相机多线程采集接口
│   ├── hikrobot/               # 海康工业相机 SDK (附带 x86_64 / arm64 驱动库)
│   ├── mindvision/             # 迈德威视相机驱动
│   ├── usbcamera/              # V4L2 通用 USB 相机支持
│   ├── cboard.hpp/.cpp         # STM32 C板控制总线抽象 (支持 SocketCAN 与 USB CDC 串口)
│   ├── cboard_serial.hpp       # 高可靠串口协议解析与时间戳插值
│   └── dm_imu/                 # 达妙 IMU 外设驱动
├── scripts/                    # 自动化脚本与离线工具
│   ├── deploy.sh               # Jetson 一键部署 (自检+引擎生成+编译+自启)
│   ├── setup_jetson.sh         # Jetson 环境初始化与依赖安装
│   ├── build_engine.sh         # TensorRT trtexec 封装脚本
│   ├── calib_camera.py         # 相机内参快速标定
│   ├── calib_handeye.py        # 手眼外参标定工具
│   ├── convert_dataset.py      # XJTLU/Reborn 数据集清洗转换
│   └── train_pose.py           # YOLO11-Pose 训练脚本
├── src/                        # 应用入口
│   ├── standard.cpp            # 步兵通用主程序 (支持 CAN / 串口切换)
│   ├── main.cpp                # 步兵 Jetson 专属高性能主程序 (Quintic Planner + 串口)
│   ├── uav_debug.cpp           # 无人机空中调试程序
│   └── sentry.cpp              # 哨兵主程序 (集成 ROS2 通信)
├── tasks/                      # 核心算法模块
│   └── auto_aim/               # 自瞄算法栈
│       ├── yolos/yolo_trt.cpp  # TensorRT YOLO11-Pose 推理引擎
│       ├── refine_armor.cpp    # 亚像素灯条几何精修
│       ├── solver.cpp          # PnP 位姿解算与坐标系变换
│       ├── tracker.cpp         # 匈牙利匹配与多目标管理
│       ├── target.cpp          # 目标状态与自适应 EKF (NIS 调节)
│       ├── aimer.cpp           # 目标预测与迎击面瞄准
│       ├── shooter.cpp         # 综合开火决策与门控判断
│       └── planner/            # 轨迹规划器 (五次多项式 / TinyMPC)
├── tests/                      # 离线回放与单元基准测试
│   └── explicit_planner_benchmark.cpp # 规划器耗时与超调量基准测试
├── tools/                      # 通用算法工具集
│   ├── extended_kalman_filter.cpp # 卡尔曼滤波基础类
│   ├── trajectory.cpp          # RK4 空气阻力与纯重力弹道求解
│   ├── hungarian.hpp           # 匈牙利数据关联算法
│   └── plotter.hpp             # PlotJuggler UDP 数据推送
├── DEPLOY.md                   # Jetson 实机部署手册与避坑指南
├── TUNING.md                   # 弹道、EKF 与云台超调调参指南
└── CMakeLists.txt              # CMake 现代化构建配置
```

---

## 四、快速上手与实机部署

### 1. Jetson Orin 一键傻瓜式部署
面向搭载 Jetson Orin NX / Nano 的实车环境，仓库已内置端到端一键部署脚本：

```bash
# 1. 克隆本仓库到 Jetson
git clone https://github.com/Air-0000/rm-vision.git ~/rm-vision
cd ~/rm-vision

# 2. 运行一键部署脚本（自动校验依赖、编译 TensorRT 引擎、构建二进制并配置权限）
./scripts/deploy.sh
```

> **详细实机接线、串口波特率匹配与排错清单请参阅 [DEPLOY.md](DEPLOY.md)。**

---

### 2. PC / NUC 开发机编译与测试

#### 依赖安装
```bash
sudo apt update && sudo apt install -y \
    git g++ cmake libopencv-dev libfmt-dev libeigen3-dev \
    libspdlog-dev libyaml-cpp-dev libusb-1.0-0-dev nlohmann-json3-dev
```

#### 编译项目
```bash
cmake -B build -DUSE_SERIAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

#### 运行规划器基准测试
```bash
./build/explicit_planner_benchmark
```

#### 运行主程序
```bash
# 步兵实车（加载 Jetson 串口配置）
./build/standard_jetson configs/jetson_standard.yaml

# 离线视频检测测试
./build/auto_aim_test configs/demo.yaml
```

---

### 3. 标定与硬件配置
1. **相机内参标定**：使用 `calibration/calibrate_camera.cpp` 或运行 `python3 scripts/calib_camera.py` 采集标定板图片，将相机矩阵与畸变系数填入对应 YAML。
2. **手眼外参标定**：运行 `python3 scripts/calib_handeye.py`，计算相机光心到云台旋转中心的平移与旋转外参矩阵。
3. **电控对接**：让电控同学根据 [docs/serial_protocol.md](docs/serial_protocol.md) 校验 0x01/0x02 下发帧与 0x03 接收帧校验码。

---

## 五、配套工具与文档索引
- 📖 [实车部署指南 (DEPLOY.md)](DEPLOY.md)：从零到实机跑通的最优实践手册。
- 🎯 [实弹调参指南 (TUNING.md)](TUNING.md)：机械零位、飞行时间迭代与 EKF 协方差调优方法。
- 🔌 [电控串口通信协议规范 (docs/serial_protocol.md)](docs/serial_protocol.md)：USB 虚拟串口 9 字节二进制协议规范。
- 📊 [数据集分析与清洗指南 (docs/B_DATASETS_ANALYSIS.md)](docs/B_DATASETS_ANALYSIS.md)：XJTLU / Reborn 数据集转换说明。
- 🛠️ [工程提交与开发规范 (docs/项目规范.md)](docs/项目规范.md)：代码风格与多传感器调试规范。

---

## 六、参考文献与致谢

本项目基于 **同济大学 SuperPower 战队** 开源的 [sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25)，感谢原战队全体成员（各提交作者见本仓库 git 历史）。

[1] Alan Day.【RM2024赛季-识别模型】深圳大学-RobotPilots[EB/OL]. RoboMaster论坛. 2025.  
[2] gaoxin.【RM2024-识别训练网络及推理代码开源】北京科技大学Reborn[EB/OL]. RoboMaster论坛. 2024.  
[3] 方俊杰. Linear Modelled Top Detector[EB/OL]. GitHub. 2023.  
[4] 陈君. rm_vision[EB/OL]. GitHub. 2023.  
[5] 桂凯. 系统辨识心得分享[EB/OL]. 知乎. 2017.  
[6] Lynch K M, Park F C. Modern Robotics: Mechanics, Planning, and Control[M]. Cambridge University Press, 2017.  
[7] Nguyen K, Schoedel S, Alavilli A, et al. TinyMPC: Model-predictive control on resource-constrained microcontrollers[C]//ICRA. IEEE, 2024: 1-7.  
[8] 王洪玺, 计泽贤, 张兰勇. 基于卡尔曼滤波的目标识别跟踪与射击系统设计[J]. Journal of Ordnance Equipment Engineering, 2022, 43(11).  

---

## 开源许可
本项目遵循 MIT License 许可开源。原始代码版权归 TongjiSuperPower 所有（见 [LICENSE](LICENSE)），本仓库新增部分同样以 MIT License 发布。欢迎广大学子交流与二次开发！
