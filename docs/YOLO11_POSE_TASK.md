# YOLO11-Pose 检测后端重写 — 任务说明

> 本仓库纯代码 BUG 已修复（见 `CHANGELOG.md`）。
> **`parse()` 重写已于 2026-07-29 完成**（用户已训出模型、导出 ONNX，输出布局经实测确认）。
> 本文件保留作为设计约束与验收依据。

---

## 0.5 已完成的配套脚本（2026-07-29 补齐）

> 用户决定不再搁置检测模块，已把训练/数据管线脚本一并写好，parse() 重写仍待模型就绪。

- **`scripts/convert_dataset.py`**（纯标准库）：公开四点/Pose 集 → 本项目 YOLO11-Pose 格式。
  支持 reborn(13)/YOLOv8-pose(17)/YOLOv7-pose(18) 自动识别；关键点按 `--src-kpt-order`
  重排为本项目 A 序；类映射支持 XJTLU 14→9（含 sentry/outpost 顺序修正）、Reborn 单类占位、自定义。
  内置 `--selftest` + `--verify`。**【已实跑 XJTLU → `C:\dataest\rm_armor_pose`】**
- **`scripts/train_pose.py`**：`yolo11n-pose.pt` 起训，读 `data/armor_pose.yaml`，导出 ONNX，
  `engine` 导出须在目标 Jetson 执行。
- **`docs/B_DATASETS_ANALYSIS.md`**：B 档逐库深度分析 + 下载决策（必下 XJTLU + Reborn）。

### 0.6 数据状态（2026-07-29 实测）
- **XJTLU 已下载 + 解压 + 转换完成** → `C:\dataest\rm_armor_pose`（7903 张 / train 7113 / val 790 / 17 字段 / A 序 / 9 类）。`data/armor_pose.yaml` 的 `path` 已指向它。
- **Reborn / White8848 的 Releases 为空、仓库内无标注数据** → 仅作代码参考，不当数据来源。
- **数据缺口（必须自采补充）**：XJTLU 四角标注只覆盖 12/14 类，**哨兵(BS/RS)无四角标注** → 转换后 `sentry=0`；`base`/`not_armor` 数据集本无。⇒ 哨兵/基地需你用海康自采并标注四角（可用 gitee `yizhi12345/armor-label`）。
- **角点顺序已锁死**：XJTLU = Reborn = B 序 `[TL,BL,BR,TR]`，脚本已重排为代码 A 序 `[TL,TR,BR,BL]`。

### 0.7 parse() 重写完成（2026-07-29，实测驱动）

不依赖 Jetson engine，直接在 PC 用 `onnxruntime` 跑 `assets/armor_pose_best.onnx` 确认了布局：

- **输出张量 `[1, 25, 8400]`**（channels-first，索引 = `c*8400 + r`）。
- 每 anchor 25 维 = `bbox(4: cx,cy,w,h) + 9 类分数 + 4 关键点×(x,y,vis)`。
- **坐标已是 640 空间像素**（ONNX 图里 DFL + `×stride` 已解码），`parse()` 只需 `/letterbox_scale` 还原原图。
- **类分数与 vis 已 sigmoid 烤入**（0~1），`parse()` 不再做 sigmoid。
- 关键点顺序 = A 序 `kpt0=TL, kpt1=TR, kpt2=BR, kpt3=BL`，与 `solver` 3D 点一致。

代码改动：
- `tasks/auto_aim/yolos/yolo_trt.cpp`：`parse()` 整体重写为 25 通道解码 + NMS（engine 未烘焙 NMS）+ 灯条颜色估计（`estimate_armor_color`，模糊时退化红/蓝二选一，避免被 `tracker` 按 `enemy_color` 滤光）。
- `tasks/auto_aim/armor.cpp`：神经网络构造函数（class_id 版）用 `assign_nn_class()` 修正旧 `armor_properties[class_id]` 查表 bug（旧表 24 项会把 `one` 错查成 `sentry`、`base` 大装甲失效）。
- `tasks/auto_aim/yolos/yolo_trt.hpp`：`class_num_` 13 → 9。

> ✅ **parse() 重写已完成（2026-07-29）**：直接在 PC 上用 `onnxruntime` 跑了 `armor_pose_best.onnx`，
> 实测确认输出 `[1, 25, 8400]`（25 通道 = 9 类方案），故无需等 Jetson engine 即可动手。详见 §0.7。

---

## 0. 背景

- 部署目标：Jetson Orin + STM32 C 板（**串口**），海康相机。
- 检测后端：YOLO11-Pose（TensorRT engine），输出 **bbox + 4 个装甲板角点 + 类分数**。
- 当前状态（2026-07-29 更新）：`parse()` **已重写**为 YOLO11-Pose 25 通道解码，旧的 best2-sim 15 通道 / YOLOV5 22 通道分支已整体移除。详见 §0.7。

---

## 1. 当前 `parse()` 的关键事实（已读源码确认）

- 文件：`tasks/auto_aim/yolos/yolo_trt.cpp` 第 244–500 行 `YOLO_TRT::parse()`。
- 张量布局假设 **channels-first**：`channels = out_dims.d[1]`，逐检测行 `row = cpu_output + r*channels`（即 `[1, C, 8400]`）。
- 置信度过滤阈值 `score_threshold_ = 0.7`（构造函数硬编码，HPP 中）。
- 当前角点映射（`row[0..7]`）是 best2-sim 的**任意布局**，**不是** solver 要求的 A 序。
- 构造 `Armor`：`armors.emplace_back(color, num, conf, box, kpts)`，其中 `kpts` 为 4 个角点。
- HPP 里 `class_num_ = 13`（注释 "4 color + 9 number"）—— 此常量当前未被 parse 使用，但语义已过时，重写时应改为 **9**（见 §4）。

---

## 2. 锁定约束（不可违背，已被其他模块写死）

1. **关键点顺序 = A 序**：`0=左上 → 1=右上 → 2=右下 → 3=左下`（顺时针）。
   - 依据：`solver.cpp` 的 `BIG/SMALL_ARMOR_POINTS`（3D 点）按此序；`armor.cpp` 神经网络构造函数用 `kpts[0]↔[3]` 取左竖边、`kpts[1]↔[2]` 取右竖边。
   - **模型标注、parse 输出、solver 3D 点必须三方一致，否则 PnP 解出翻转位姿。**
2. **类别体系 = 9 类**（沿用本项目，颜色不进类名）：
   `one, two, three, four, five, sentry, outpost, base, not_armor`（见 `armor.hpp` 的 `ArmorName`）。
   - 公开集（如 XJTLU 14 类）需重映射成 9 类（丢掉颜色维）。
3. 数据集格式见 `data/armor_pose.yaml`（`kpt_shape: [4,3]`）与 `docs/DATASETS.md`。

---

## 3. 待办（核心改动）

> ✅ 本节全部已完成（2026-07-29），保留作为验收与设计依据。

### 3.1 确认模型输出张量布局（已完成）
实测 `armor_pose_best.onnx` → `output0 = [1, 25, 8400]`，即 **9 类方案 C=25**（已确认，无需等 Jetson engine）。
- 单类方案才会是 C=17；本项目走 9 类，故 25。
- channels-first，索引 `c*8400 + r`，与 parse 假设一致。

### 3.2 重写 parse() 关键点解析
- 按固定偏移取 4 个关键点 `(x, y, vis)`，顺序严格 **A 序**（左上→右上→右下→左下）。
  - 17 通道示例偏移：kpt0=[5,6], kpt1=[8,9], kpt2=[11,12], kpt3=[14,15]，vis 在 +2 处。
  - 25 通道：bbox[0..3] + class[4..12]，kpts 从 [13] 起每 3 个一组。
  - **实际偏移以 3.1 打印的维度为准，不要硬抄示例。**
- `visibility` 低于阈值的关键点 → 丢弃该检测（或做插值补全）。

### 3.3 类分数 → ArmorName
- argmax 类分数得到 `0~8`，直接映射到 `ArmorName` 枚举（9 类对应表见 `armor.hpp`）。

### 3.4 颜色（红/蓝）来源决策（必须定）
9 类不含颜色，需决定 `Armor::color` 谁来给：
- **推荐**：沿用 `refine_armor.cpp::refine_armor_corners()` 的灯条颜色判断（读左右灯条区域判 R/B）。
- 或单独加颜色分类。
- 定下后，构造 `Armor` 时传正确的 `color`（不要再像旧代码那样从 class 推 color）。

### 3.5 letterbox 反归一化（已完成）
- 实测确认 YOLO11-Pose 输出 `(cx, cy, w, h)` 与关键点 **已是 640 空间像素**（DFL+stride 已在 ONNX 图内解码），**不是归一化值**。
- 故 `parse()` 只需 `原图像素 = 640空间坐标 / scale`（scale = letterbox 缩放比，见 `preprocess`），无需再乘 `input_w_`。
- 关键点同理：`kx_orig = kx / scale`。

### 3.6 清理
- 删除/替换 parse() 内旧的 best2-sim 15 通道、YOLOV5 22 通道分支。
- 更新 `yolo_trt.hpp` 的 `class_num_` 注释/取值为 9。
- `yolo_trt.cpp` 顶部与 `yolo_trt.hpp` 注释里 "best2-sim" 等旧描述改为 YOLO11-Pose。

---

## 4. 验收

- 端到端：放入 `.engine` 后，`./build/standard configs/jetson_standard.yaml` 能正确检测装甲板，
  输出四角（顺序 A 序）+ 编号；PnP 解算位姿正确，跟踪稳定。
- 建议自测：构造一组已知四角（A 序）的假输出，验证 parse() 给出的 `Armor::points` 顺序与
  `solver.cpp` 的 `BIG/SMALL_ARMOR_POINTS` 一一对应。

---

## 5. 相关文件

| 文件 | 角色 |
|------|------|
| `tasks/auto_aim/yolos/yolo_trt.cpp` | `parse()` 主逻辑（✅ 已重写为 25 通道） |
| `tasks/auto_aim/yolos/yolo_trt.hpp` | `class_num_=9`（✅ 已更新） |
| `tasks/auto_aim/armor.cpp` | 神经网络构造按 `kpts[0..3]` = 左上..左下（已锁死，勿改顺序） |
| `tasks/auto_aim/solver.cpp` | `BIG/SMALL_ARMOR_POINTS` A 序 3D 点 |
| `tasks/auto_aim/refine_armor.cpp` | 灯条颜色判断（颜色来源参考） |
| `data/armor_pose.yaml` | YOLO11-Pose 数据集配置模板（kpt_shape=[4,3]，A 序，9 类） |
| `docs/DATASETS.md` | 公开数据集清单与格式差异 |
| `assets/README.md` | 模型文件放置说明 |
