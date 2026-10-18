# B 档 Pose / 四点数据集 · 深度分析 + 下载决策

> 配套：`docs/DATASETS.md`（总索引）、`data/armor_pose.yaml`（训练配置）、
> `scripts/convert_dataset.py`（转换）、`scripts/train_pose.py`（训练）。
> 更新：2026-07-29

本项目检测后端 = **YOLO11-Pose**（bbox + 4 个装甲板平面四角 + 9 类分数）。
因此**带关键点的四点/Pose 集**才是真正能起步的，普通检测集（A 档）只能当大底料。
本文把 B 档逐库拆开，给出「该下哪些 + 下到哪 + 怎么转」的明确结论。

> ⚠️ **实测更正（2026-07-29）**：
> - **Reborn 主仓库与 White8848 仓库的 GitHub Releases 均为空**，仓库内也只有训练/推理代码模板 + 通用权重，**无标注数据集可拉**。真实四角数据来源 = XJTLU（百度云）。
> - **XJTLU 已下载 + 解压 + 转换完成**（落点 `C:\dataest\rm_armor_pose`）：13 字段格式、B 序、14→9 类、7903 张。详见 §1.2。
> - Reborn / White8848 的价值是「代码参考 + 标签格式确认（13 数 / B 序）+ coco2yolo 转换脚本」，不是现成数据。
> - **北科大 Reborn 推理仓库额外价值**：`RebornVision/Reborn-Vision-2024-armor-Inference` 用**海康 6mm 镜头**（与你同款！），模型输出红蓝 + 灯条四角 + 独立数字分类 ROI，其 C++ 推理可参考我们的 TensorRT 路径。

---

## 0. 结论先行：该下哪些

| 优先级 | 数据集 | 下不下 | 理由 |
|---|---|---|---|
| 🟢 **必下** | **XJTLU** 四点模型 | ✅ 下 | 唯一现成的**带编号**四点集（14 类），2000 张、百度云直链、标签现成，是直接训 9 类模型的主种子 |
| 🟢 **推荐下** | **北科大 Reborn** | ✅ 下 | YOLOv8-pose 四点格式，顺序已确认（左上→左下→右下→右上）；几何参考极佳；数字分类独立（编号标签缺失，仅作几何预训练） |
| 🟡 **可选** | **White8848/Yolov8-Armor** | 视情况 | 自带 `train.py`/`export.py`/`coco2yolo.py` 与 yaml，可直接改造成 YOLO11-pose 训练模板 |
| ⚪ 参考 | GKD 五点 / SJTU 教程 / gitee yizhi12345 | 不下（看文档即可） | 五点/教程/标注工具，作实现参考，非训练种子 |
| 🔴 **最关键** | **自采实车数据** | 必须 | 公开集光照/相机/场地与你的 Jetson+海康差异大，最终精度靠自采 |

**一句话**：先下 **XJTLU**（主力编号训练）+ **Reborn**（四点几何参考），用本项目脚本转成 A 序/9 类，再大量补自采实车数据。

---

## 1. 逐库分析

### 1.1 北科大 Reborn RM2024 ⭐ 四点格式最贴近
- **仓库**：`xieyaowei/RM-Armor-Detect`（训练）、`RebornVision/Reborn-Vision-2024-armor-Inference`（C++/OpenVINO 推理，59★）
- **标注格式（已确认）**：每行 **13 个数** = `class` + `bbox(4)` + `灯条四角(8，无 visibility)`
  - bbox：`cx cy w h`（归一化）
  - 角点顺序（原文）：**左上(x1,y1) → 左下(x2,y2) → 右下(x3,y3) → 右上(x4,y4)**
    → 即 **B 序 `[TL, BL, BR, TR]`**，与本项目的 A 序 `[TL, TR, BR, BL]` 不同，需重排。
- **类体系**：pose 模型是**单类（装甲板）**；**数字编号由独立分类模型**完成（取灯条中间 ROI 做数字识别）。⇒ 其 pose 标签**不含编号**，不能直接用于本项目 9 类编号训练，但四角几何极有价值。
- **关键点语义**：「灯条四角」对标准装甲板 = 装甲板平面四角（左右灯条外缘即装甲板左右边），与 `solver.cpp` 的 3D 点语义一致，可对齐。
- **下载**：两个 GitHub 仓库直接 clone 即可（无需百度云）。
- **用途**：① 四点几何预训练 / 格式参考；② 拿来核对「B 序→A 序」重排对不对。
- **本脚本调用**：
  ```bash
  python scripts/convert_dataset.py --src data/raw/reborn --out data/rm_armor_pose_reborn \
      --format reborn --src-kpt-order "TL BL BR TR" --preset reborn
  ```

### 1.2 XJTLU 西浦 GMaster 2023 ⭐⭐ 主种子（带编号）【已下载+转换完成】
- **仓库**：`zRzRzRzRzRzRzR/YOLO-of-RoboMaster-Keypoints-Detection-2023`
- **类（已确认，见解压后 `classes.txt`）**：14 类
  `['B1','B2','B3','B4','B5','BO','BS','R1','R2','R3','R4','R5','RO','RS']`
  （蓝/红 × 1~5 + 前哨 BO/RO + 哨兵 BS/RS）
- **下载（百度云直链）**：
  ```
  https://pan.baidu.com/s/1ayRI1MMw40ae4kuFZCXK_Q
  提取码: XPGM
  ```
- **实测格式（2026-07-29 解压后核实）**：
  - 标签**混合格式**：13 字段（class+bbox4+4角点8，无 vis）= 13506 行；5 字段（纯 bbox 检测，无关键点）= 20986 行。
  - **不是**之前猜的 YOLOv7-pose 18 字段，而是与 Reborn 相同的 **13 字段**格式。
  - 解压结构 `XJTLU_2023_Detection_ALL/{images,labels}`，labels/ 扁平（无 train/val 子目录），且含一个嵌套子目录 `labels/labels`（仅 5 字段，已忽略）。
- **角点顺序（已实测锁死为 B 序）**：全量几何统计 **83.4%** 的标注符合 `[TL,BL,BR,TR]`（左上→左下→右下→右上），与 Reborn 一致；**必须重排为本项目 A 序 `[TL,TR,BR,BL]`**。
- **⚠️ 关键缺口：哨兵(BS/RS)无四点标注**：13 字段标签里**完全不含类 6(BS)/13(RS)**，哨兵只在 5 字段检测标签出现。⇒ 转换后 `sentry(5)=0`。base(7)/not_armor(8) 数据集本就无。训练种子实际可用 **6 类**（one~five + outpost）。哨兵/基地需自采补充。
- **转换结果（已生成）**：`C:\dataest\rm_armor_pose`
  - 7903 张图 + 7903 标签，17 字段（class+bbox4+4×3，vis=2），A 序，9 类
  - 划分：train 7113 / val 790（确定性切分，seed=2026）
  - train 各类：one 1709 / two 2338 / three 1439 / four 4134 / five 1827 / outpost 657（sentry/base/not_armor=0）
  - 映射验证：`预测==实测` 完全一致
- **本脚本调用（已执行）**：
  ```bash
  python scripts/convert_dataset.py \
      --src "C:/dataest/xjtlu_extracted/XJTLU_2023_Detection_ALL" \
      --out "C:/dataest/rm_armor_pose" \
      --format reborn --src-kpt-order "TL BL BR TR" --preset xjtlU
  ```

### 1.3 White8848 / Yolov8-Armor
- **仓库**：`White8848/yolov8_armor_detector`
- **内容**：YOLOv8-pose 四点检测（灯条四关键点），自带 `armor-four-points.yaml`、`yolov8-pose.yaml`、`train.py`、`export.py`(onnx)、`coco2yolo.py`、`predict.py`。
- **类 / 关键点顺序**：README 未列，需 clone 后读其 yaml 确认（本次 raw 抓取 404，以本地为准）。
- **用途**：**训练 / 导出流水线模板**——把它改成 YOLO11-pose + 本项目 yaml 即可。
- **下载**：GitHub clone。

### 1.4 GKD Five-Point-Dataset（HaoqinHong）
- yolov5-face **五点**（灯条两端 + 中心），返回灯条位置便于解算。
- 非「装甲板平面四角」，需后处理转换，**不直接作种子**，作参考。

### 1.5 SJTU 教程（sjtu-robomaster-team）
- YOLOv5-keypoints 四点教程（`RM-keypoint-4-9-Oplus`），含训练脚本。
- **用途**：学习参考（理清四点 + 9 类训练套路）。

### 1.6 gitee yizhi12345
- `armor-label`：标注工具，支持 pose 4 关键点导出（自采数据标注时用）。
- `bloodbar`：YOLOv12-pose 血条 C++ 推理参考。

---

## 2. 横向对比表

| 数据集 | 类数 | 关键点 | 顺序(源) | 标签格式 | 编号标签 | 下载方式 | 推荐度 |
|---|---|---|---|---|---|---|---|
| **XJTLU** | 14（红蓝×5+前哨+哨兵） | 4（装甲板四角） | 待 verify | YOLOv7-pose(17/18) | ✅ 有 | 百度云 XPGM | 🟢 主种子 |
| **Reborn** | 1（数字独立） | 4（灯条四角≈装甲板四角） | **TL,BL,BR,TR**(B 序,已确认) | 13 数(无 vis) | ❌ 无 | GitHub clone | 🟢 几何参考 |
| **White8848** | 读 yaml | 4（灯条） | 读 yaml | YOLOv8-pose | 待定 | GitHub clone | 🟡 模板 |
| GKD | — | 5（灯条） | — | yolov5-face | — | GitHub | ⚪ 参考 |
| SJTU | 9 | 4 | — | YOLOv5-kpt | ✅ | GitHub | ⚪ 教程 |
| yizhi12345 | — | 4 | — | 标注工具 | — | gitee | ⚪ 工具 |

---

## 3. 转换映射速查（脚本已实现，见 `scripts/convert_dataset.py`）

### 3.1 XJTLU 14 → 本项目 9 类（按「代码」映射，规避顺序差异）
| XJTLU | 代码 | → 本项目 |
|---|---|---|
| B1 / R1 | 1 | one(0) |
| B2 / R2 | 2 | two(1) |
| B3 / R3 | 3 | three(2) |
| B4 / R4 | 4 | four(3) |
| B5 / R5 | 5 | five(4) |
| BO / RO | O | outpost(6) |
| BS / RS | S | sentry(5) |

> ⚠️ 注意：XJTLU 顺序 `…B5,BO,BS…` 中 BO 在前、BS 在后；本项目 `…five,sentry,outpost…`
> 中 sentry(5) 在前、outpost(6) 在后 —— **顺序相反**。脚本按「代码(O/S)」而非索引映射，已正确处理。

### 3.2 Reborn B 序 → 本项目 A 序 重排
源顺序 `[TL, BL, BR, TR]`，目标 `[TL, TR, BR, BL]`：
```
reorder = [0, 3, 2, 1]   # 源点 j 落入标准槽位 CORNERS.index(S[j])
# 即：src0(TL)→A0, src3(TR)→A1, src2(BR)→A2, src1(BL)→A3
```
自测已验证（见脚本 `--selftest`）。

---

## 4. 下载 → 落盘 → 转换 操作步骤

### 4.1 落盘位置（遵循项目约定，置于开发副本内）
```
C:/Projects/rm_infantry_aim/data/
├── raw/
│   ├── xjtlu/          # 百度云下载解压
│   ├── reborn/         # git clone
│   └── white8848/      # git clone
└── rm_armor_pose/      # 转换输出（训练用）
```

### 4.2 转换（主力：XJTLU）
```bash
cd C:/Projects/rm_infantry_aim

# 1) 先核对 XJTLU 角点顺序（拿一张 label 对照图片肉眼确认）
python scripts/convert_dataset.py --verify data/raw/xjtlu/labels/train/xxx.txt

# 2) 转换（14→9，自动去色，B序则改 --src-kpt-order）
python scripts/convert_dataset.py \
    --src data/raw/xjtlu --out data/rm_armor_pose \
    --format auto --src-kpt-order "TL TR BR BL" --preset xjtlU

# 3) 把自采数据也按同样流程并入（或直接丢进 rm_armor_pose/images|labels）
```

### 4.3 改训练配置
编辑 `data/armor_pose.yaml`，把 `path:` 指向转换输出：
```yaml
path: C:/Projects/rm_infantry_aim/data/rm_armor_pose
```

### 4.4 训练（在 Jetson / 训练机）
```bash
pip install ultralytics torch torchvision
python scripts/train_pose.py --data data/armor_pose.yaml --epochs 200 --imgsz 640 --batch 32
```

---

## 5. 风险与必做验证

1. **角点顺序必须核对**：XJTLU / White8848 顺序未由官方文档坐实，下载后务必 `--verify` + 对照图片确认；错序会让 `solvePnP` 解出翻转位姿。
2. **数字标签缺口**：Reborn 无编号、XJTLU 仅 2000 张 → 必须补**自采实车数据**（你的海康 + 场地光照）才能打到可用精度。
3. **颜色不参与类**：本项目 9 类不含红/蓝，颜色由 `refine_armor.cpp` 灯条颜色判断给出（见 `docs/YOLO11_POSE_TASK.md` §3.4）。
4. **engine 与架构绑定**：TRT engine 必须在**目标 Jetson** 上构建（`train_pose.py --export engine`），不能跨机器复用。

---

## 6. 相关文件
- `docs/DATASETS.md` — 数据集总索引（含 A 档普通检测集）
- `data/armor_pose.yaml` — YOLO11-Pose 训练配置（kpt_shape=[4,3]，9 类，A 序）
- `scripts/convert_dataset.py` — 本转换脚本（stdlib-only，Jetson 可跑）
- `scripts/train_pose.py` — 训练 + ONNX/TRT 导出
- `docs/YOLO11_POSE_TASK.md` — `parse()` 重写任务（待模型就绪）
