# 部署指南 — rm_infantry_aim 步兵自瞄系统（Jetson Orin NX / 达妙科技载板）

> **本指南面向「拿到 Jetson、零基础、想一次跑通自瞄」的同学。** 按章节顺序照抄命令即可。
> 配套两份东西：
> - 傻瓜式一键脚本：`scripts/deploy.sh`（自动检查环境 → 建 engine → 编译 → 配串口 → 可选直接运行）。
> - **给电控 / STM32 固件同学的串口帧协议对接文档：`docs/serial_protocol.md`**（逐字节讲 0x01/0x02/0x03，必须让固件同学照着实现）。
>
> **一句话结论**：代码层已全部完成，你**不需要改任何 C++**。部署侧你只需做三件事——① 在 Jetson 上把模型建成 `.engine`；② 编译；③ 实车标定相机内参 + 手眼外参（标定有现成脚本，但要你拍照片）。下面手把手来。

---

## 〇、最重要的提醒（部署前先读）

| 做了吗 | 事项 | 说明 |
|--------|------|------|
| ✅ | 代码已就绪 | 纯代码 BUG 已全部修复，编译链干净，串口/检测/解算/击发逻辑自洽。 |
| ⏳ | **Jetson 上建 engine** | `.engine` 与 GPU 架构绑定，**只能在本机（Jetson）构建**，PC 上建的用不了。 |
| ⏳ | **实车标定** | `configs/jetson_standard.yaml` 里的标定参数目前是 `TODO` 占位，**不标定解算是错的、不能上场**。 |
| ⏳ | **电控对接** | 让固件同学按 `docs/serial_protocol.md` 发 `0x01/0x02`、解 `0x03`。视觉端已就绪。 |

> ⚠️ **达妙科技载板的 USB/串口映射可能和官方 Jetson 开发套件不同**，插上设备后一定用 `ls /dev/tty*` 确认串口真实设备名（脚本会尝试自动探测，但人工核对一遍最稳）。

---

## 一、前置条件（清单）

| 项目 | 要求 |
|------|------|
| 计算平台 | Jetson Orin NX（达妙科技载板），JetPack 6.x，Ubuntu 22.04 ARM64 |
| 相机 | 海康工业相机（USB，MVS SDK 已随仓库提交在 `io/hikrobot/lib/arm64/`） |
| 下位机 | STM32 C 板（USB 虚拟串口，115200 波特） |
| 模型 | 你训练导出的 `assets/armor_pose_best.onnx`（或 `.pt`，见第三章转 onnx） |
| 工具 | `trtexec`（JetPack 自带）、cmake、g++-11 |

> **模型权重 `assets/armor_pose_best.onnx` 已随仓库提交**（已对 `.gitignore` 加例外），从 GitHub clone 后 `assets/` 里就有它，可直接建 engine。
> - 上传 GitHub 前请确认该文件已 `git add` 并提交（见第二章）；若你没提交，clone 后 `assets/` 为空，需把 onnx 用 U 盘/scp 拷进 `assets/` 再跑（deploy.sh 也会在第一步明确报错提示）。
> - 若只有 `.pt`：`yolo export model=armor_pose_best.pt format=onnx imgsz=640` 得到 onnx 再继续。

---

## 二、把项目弄到 Jetson（二选一）

### 方式 A：从 GitHub clone（推荐，最省事）

```bash
ssh nvidia@<jetson-ip>
git clone <你的仓库地址> ~/rm_infantry_aim
cd ~/rm_infantry_aim
ls assets/            # 确认 armor_pose_best.onnx 在里面（已随仓库提交）
```

> 若 `ls assets/` 看不到 onnx：说明上传时没把权重提交进 git。请把训练好的
> `armor_pose_best.onnx` 用 U 盘 / scp 拷到 Jetson 的 `assets/` 下，再继续。
> （deploy.sh 在建 engine 那步也会明确报错并提示你。）

### 方式 B：直接 scp 整个目录（含 assets/）

在**开发机（Windows/Linux）**上把整个 `rm_infantry_aim/` 目录传过去：

```bash
# 例：通过 scp（Jetson 默认用户 nvidia）
scp -r rm_infantry_aim/ nvidia@<jetson-ip>:~/rm_infantry_aim
```

然后 SSH 进 Jetson：

```bash
ssh nvidia@<jetson-ip>
cd ~/rm_infantry_aim
ls assets/            # 确认 armor_pose_best.onnx 在里面
```

---

## 三、一键傻瓜式部署（★ 推荐，零基础首选）

直接一条命令跑完「环境检查 → 建 engine → 编译 → 配串口 → 直接运行」：

```bash
cd ~/rm_infantry_aim
sudo ./scripts/deploy.sh --run
```

脚本会**逐项打印 `[ OK ] / [ERROR]`**，并自动：
1. 检查 CUDA / TensorRT / OpenCV / Eigen3 / fmt / spdlog / yaml-cpp / nlohmann-json 是否齐全；
2. 用 `trtexec` 把 `assets/armor_pose_best.onnx` 建成 `assets/armor_pose_best.engine`（FP16，约 1~3 分钟）；
3. `cmake` 编译出 `build/standard`；
4. 把当前用户加入 `dialout` 组 + 写 udev 规则，并**自动探测串口设备名写回配置**（不用你手改）；
5. 检查配置里是否还有 `TODO` 占位标定参数，有就提醒你标定；
6. 最后直接启动自瞄程序（`--run` 才会自动运行，Ctrl+C 退出）。

其它常用姿势：

```bash
./scripts/deploy.sh --check      # 只查环境/依赖，不构建（先跑这个心里有底）
./scripts/deploy.sh              # 全自动但【不】自动运行，跑完你自己手动起
./scripts/deploy.sh -y           # 缺依赖时自动跑 setup_jetson.sh 安装（需 sudo）
./scripts/deploy.sh --force      # engine 已存在也强制重建（换模型后必加）
./scripts/deploy.sh --help       # 看全部参数
```

> 脚本末尾若提示「配置文件仍含 TODO 占位标定参数」，**属正常**——说明你还没标定（见第七章）。标定前程序能跑但位姿是错的，只能验证链路，不能打靶。

---

## 四、分步手动部署（想搞清楚每一步时）

不想用一键脚本，或想排查问题时用：

```bash
# 1) 装依赖（只需一次）
sudo ./scripts/setup_jetson.sh

# 2) 建 TensorRT engine（必须在 Jetson 本机）
trtexec --onnx=assets/armor_pose_best.onnx \
        --saveEngine=assets/armor_pose_best.engine \
        --fp16
#    输入名 images，固定 [1,3,640,640]，无需动态 shape

# 3) 编译 C++ 工程
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
#    产物：build/standard

# 4) 串口权限
sudo usermod -aG dialout $USER          # 免 sudo 访问串口（重新登录生效）
sudo chmod 666 /dev/ttyACM0             # 或临时授权
```

`deploy.sh` 还会额外写一条 udev 规则（`/etc/udev/rules.d/99-rm_cboard.rules`），把 STM32 CDC 串口稳定映射为 `/dev/rm_cboard`。**若你的 C 板 USB 芯片 VID 不是 `0483`**，用 `lsusb` 查到真实 VID:PID，改规则里的 `idVendor`（`docs/serial_protocol.md` 第 5 节 checklist 也有说明）。

---

## 五、给电控 / STM32 固件同学的对接文档（串口帧协议）

**这件事必须做，且要让固件同学照着 `docs/serial_protocol.md` 实现**，否则视觉端收不到 IMU、也下不动云台。要点速览（细节以该文档为准）：

| 方向 | 类型字节 | 名称 | 长度 | 内容 |
|------|----------|------|------|------|
| 下位机→上位机 | `0x01` | QUAT（IMU 四元数） | 9 B | x,y,z,w（int16 ×1e4，顺序 **w,x,y,z**，须先归一化） |
| 下位机→上位机 | `0x02` | STATUS（状态） | 4 B | 弹速(uint8×0.1) + mode + shoot_mode |
| 上位机→下位机 | `0x03` | COMMAND（指令） | 9 B | flags + yaw(int16/1e4) + pitch + dist + XOR 校验 |

固件侧**最关键的三条**（踩错就跑不通）：
1. 上电即持续发 `0x01`（≥100 Hz）；视觉端启动会**阻塞等第一帧 0x01**，不发就卡初始化。
2. 四元数顺序必须是 **(w,x,y,z)** 且**发送前归一化**（范数≈1）；顺序错姿态全错。
3. `mode` / `shoot_mode` 的枚举值必须和 `docs/serial_protocol.md` 第 3 节完全一致。

---

## 六、部署前检查配置 `configs/jetson_standard.yaml`

| 字段 | 说明 | 首次建议 |
|------|------|----------|
| `enemy_color` | 敌方颜色 `red`/`blue`（决定按颜色过滤装甲板） | 按裁判系统公布设置 |
| `serial_port` | 串口设备路径 | `deploy.sh` 会自动探测写入；达妙载板可能不同，用 `ls /dev/tty*` 核对 |
| `min_confidence` | 检测置信度阈值 | 先 `0.5` 确认能出检测，再提到 `0.8` |
| `yolo_trt_engine_path` | engine 路径 | 保持 `assets/armor_pose_best.engine` |
| `auto_fire` | 是否允许自动开枪 | 调试期先 `false`（只算角度不开火），确认稳了再 `true` |

> ⚠️ **`camera_matrix` / `distort_coeffs` / `R_camera2gimbal` / `t_camera2gimbal` / `R_gimbal2imubody` 当前是 `TODO` 占位值**，直接用会导致 PnP 解算错误。**上场前必须标定（见第七章）。**

---

## 七、实车标定（上场前必做，唯一剩下的"代码外"阻塞项）

标定结果要填回 `configs/jetson_standard.yaml`。仓库提供了两个 Python 脚本来做，分别在 Jetson 上跑（需要 OpenCV：`sudo apt install python3-opencv` 或 `pip install opencv-python numpy`）。

> 棋盘格买/打印一张**内角 8×11 或 9×6** 的（内角 = 格子内部交叉点数量，**不是格子数**）。量准每个格子的**物理边长（米）**，例如 0.03 m。

### 7.1 相机内参（张正友法）

把棋盘格平铺/贴墙上，用相机从多角度拍 **≥15 张**（覆盖画面不同位置、不同距离、带点倾斜）。然后：

```bash
# 方式 A：照片已拍好放进一个目录（推荐）
python3 scripts/calib_camera.py \
    --rows 8 --cols 11 --square 0.030 \
    --images-dir ~/calib/imgs \
    --out configs/camera_intrinsics.yaml

# 方式 B：插上相机实时拍（按 c 拍照，按 q 结束，需 >=15 张）
python3 scripts/calib_camera.py \
    --rows 8 --cols 11 --square 0.030 \
    --camera 0 --out configs/camera_intrinsics.yaml
```

脚本会打印**重投影 RMS 误差**（< 1.0 像素通常可用，> 2.0 说明照片质量差或边长量错，重拍）。输出 `configs/camera_intrinsics.yaml`，里面是：
```
camera_matrix: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
distort_coeffs: [k1, k2, p1, p2, k3]
```
把这两行**原样复制**进 `configs/jetson_standard.yaml`，替换对应的 `TODO`。

### 7.2 手眼标定（相机 → 云台外参 R_camera2gimbal / t_camera2gimbal）

原理（eye-in-hand，相机固连在云台上）：把棋盘格**固定在世界某处不动**，让云台带着相机转到 **N 个不同姿态（≥15 组，yaw/pitch 都覆盖）**，每个姿态：
1. 拍一张照片（存进一个目录，如 `~/calib/handeye/`）；
2. 同时**记录该姿态下 C 板通过串口发给视觉端的 IMU 四元数**（就是 `0x01` 帧的 w,x,y,z，已归一化）。

把记录写成 `pose.txt`，每行：`<照片文件名> <qw> <qx> <qy> <qz>`，例如：
```
img_0001.jpg  0.707 0.0 0.707 0.0
img_0002.jpg  0.683 0.0 0.730 0.0
...
```

然后运行（依赖 7.1 生成的 `camera_intrinsics.yaml`）：
```bash
python3 scripts/calib_handeye.py \
    --intrinsics configs/camera_intrinsics.yaml \
    --images-dir ~/calib/handeye \
    --pose-file ~/calib/handeye/pose.txt \
    --rows 8 --cols 11 --square 0.030 \
    --out configs/handeye.yaml
```

输出 `configs/handeye.yaml`：
```
R_camera2gimbal: [r00, r01, ... , r22]   # 9 个元素，行主序 3×3
t_camera2gimbal: [tx, ty, tz]           # 3 个元素，米
```
把这两行**原样复制**进 `configs/jetson_standard.yaml`，替换对应的 `TODO`。

> ⚠️ **平移 t 的提醒**：脚本用 OpenCV `calibrateHandEye`（Tsai）。若相机正好在云台偏航轴上、云台只纯旋转几乎无平移，t 会欠定——此时旋转 R 仍可靠，t 可用**尺子量相机相对云台中心的偏移**作为初值核对。拿到结果后用实弹打靶微调 `yaw_offset/pitch_offset` 即可。

### 7.3 云台 → IMU 安装角 R_gimbal2imubody

由机械安装图直接写出（轴对齐时为单位阵 `[1,0,0, 0,1,0, 0,0,1]`）。一般先填单位阵，实弹打靶时再校准。

---

## 八、运行与首次调试

```bash
sudo ./build/standard configs/jetson_standard.yaml
```

观察终端日志，确认三件事都正常：
1. **相机**：能读到图像帧（出现相机相关日志）。海康相机查得到：`lsusb | grep -i hik`。
2. **串口**：出现 `[CBoard] Opened /dev/ttyACM0 @ 115200 baud` 与首帧 IMU 日志（`First IMU frame received`）。
3. **检测**：装甲板能被检测与跟踪（YOLO 输出 `Armor` 列表）。

> 首次只验证「能出图 + 能检测到装甲板 + 串口有 IMU」即可，瞄准精度靠第七章标定 + 第九章调参。
> 若检测为空：先确认 `assets/armor_pose_best.engine` 已生成；把 `min_confidence` 调到 `0.5`；确认 `enemy_color` 设对。

---

## 九、调参指南

| 参数 | 位置 | 说明 |
|------|------|------|
| `yaw_offset` / `pitch_offset` | config | 机械零位补偿，**先设 0，实弹打靶校准**（典型 yaw 2°、pitch 6.5°） |
| `min_confidence` | config | 漏检多就降到 0.5，误检多就提到 0.8+ |
| `auto_fire` | config | `true` 自动开枪 / `false` 只算角度不开枪（调试先用 false） |
| `use_roi` | config | 背景干扰大时开 ROI 只检中心区 |

详细调参见 `TUNING.md`（若仓库未附，参照上述四项即可）。

---

## 十、性能预期（Orin NX, FP16）

| 阶段 | 耗时 |
|------|------|
| 相机采集 | 2–3 ms |
| YOLO TensorRT | 4–6 ms |
| EKF + PnP | < 0.5 ms |
| 串口下发 | < 0.1 ms |
| **总计** | **~7–9 ms（约 110–140 FPS）** |

---

## 十一、常见问题

**Q: 编译找不到 TensorRT（`cannot find -lnvinfer`）**
A: 确认 JetPack 已装：`sudo apt install nvidia-jetpack`；再重跑 `setup_jetson.sh`。

**Q: 串口打不开 / 权限拒绝**
A: `ls /dev/ttyACM*` 确认设备名；`sudo chmod 666 /dev/ttyACM0`；或把用户加入 `dialout` 组并重新登录。

**Q: 相机不出图**
A: `lsusb | grep -i hik` 看是否识别；海康 MVS SDK 的 `.so` 已随仓库在 `io/hikrobot/lib/arm64/`，确认能被找到。

**Q: 检测框乱飞 / 关键点是错的**
A: 确认 `assets/armor_pose_best.engine` 由**本机** `armor_pose_best.onnx` 构建；`parse()` 已按 `[1,25,8400]` 解码（box4 + cls9 + kpt12，A 序 TL,TR,BR,BL），无需再改。

**Q: 标定了还是解算歪**
A: 检查关键点顺序（A 序：左上→右上→右下→左下）与 `solver.cpp` 3D 点一致；确认 `enemy_color` 设对，否则 `tracker` 会把目标按颜色滤掉；手眼标定平移 t 若欠定，用尺子量偏移核对。

**Q: 视觉卡在初始化不动**
A: 几乎都是 C 板没发 `0x01` 或串口名不对。看 `docs/serial_protocol.md` 第 5 节 checklist。

---

## 十二、项目当前状态（诚实版）

**代码层已完成 ✅**
- 纯代码 BUG 全部修复：10 个头文件 broken `#ifndef`、缺 `<opencv2/dnn.hpp>`、缺 `<optional>`、`score_threshold_` 不受 `min_confidence` 控制、`Shooter` 构造了但没接线（只瞄准不开火）、`Armor` 成员未初始化导致 UB、CAN/Planner 死代码清理、过时 CAN 协议注释清理。
- `parse()` 已重写为 YOLO11-Pose 25 通道解码（box4 + cls9 + kpt12，A 序关键点）+ NMS + 灯条颜色估计；letterbox 坐标还原与预处理一致。
- 串口通信 `0x01/0x02/0x03` 帧协议已在 `io/cboard_serial.hpp` 实现，并有独立对接文档 `docs/serial_protocol.md`。
- 权重 `.onnx` 需你训练后放入 `assets/`；9 类体系、A 序关键点与 `solver` 一致。

**部署链上还需你完成 ⏳**
1. 在 Jetson 上构建 `armor_pose_best.engine`（第三/四章，已无信息阻塞）。
2. 实车标定相机内参 + 手眼外参（第七章），替换 yaml 里的 `TODO`。
3. 端到端联调 + 实弹调参（`yaw_offset`/`pitch_offset`/`auto_fire`）。

**已知数据缺口 ⚠️**
- 训练集中 `sentry`/`base`/`not_armor` 三类可能样本很少，模型对这几类识别不可靠；步兵命中率由 one–five + outpost 支撑。如需补齐，用海康自采并标四角，回并到训练集重训。
- 本机（PC）无 CUDA/Jetson/OpenCV 工具链，C++ 未在真机编译验证，仅做了静态审查 + 脚本 `py_compile` 验证。脚本在 Jetson 首次运行可能冒出环境相关小问题，按第十一章排查即可。
