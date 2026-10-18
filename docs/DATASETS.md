# RoboMaster 步兵自瞄 — 训练数据集清单（YOLO11-Pose）

> 本文件整理可用于训练本项目 YOLO11-Pose 装甲板检测模型的数据集，含获取方式、格式差异与对齐要点。
> 目标模型：`tasks/auto_aim` 中的 YOLO11-Pose（输出 bbox + 4 个关键点，用于 PnP 解算装甲板位姿）。
> 更新日期：2026-07-29

## 1. 为什么必须用 Pose 格式

普通目标检测只输出水平 bbox（5 个数），无法还原装甲板的倾斜姿态。本项目的 `solver` 依赖 **4 个角点的像素坐标**做 IPPE-PnP 解算，因此模型必须同时输出 **bbox + 4 个关键点**。

YOLO11-Pose 单目标标注格式（每行一个目标，坐标全部归一化到 0~1）：

```
class_id  cx  cy  w  h  x1 y1 v1  x2 y2 v2  x3 y3 v3  x4 y4 v4
#           └─bbox─┘   └────── 关键点1（左上） ──────┘  ...  关键点4
```

- 每个关键点 = `(x, y, visibility)`，visibility ∈ `{0=不可见, 1=被遮挡, 2=可见}`。
- 数据集 yaml **必须**包含 `kpt_shape: [4, 3]`，否则训练直接报错。

## 2. 格式差异速查

| 类型 | 每行字段数 | 关键字段 | 能否直接训 Pose |
|------|-----------|---------|----------------|
| 普通检测 detection | 5 | class cx cy w h | ❌ 需补标四角 |
| OBB 旋转框 | 9 | class + 4 角点（无可见性） | ❌ 需转关键点格式 |
| **Pose 四点** | 17 | class + bbox + 4×(x,y,v) | ✅ 直接可用 |

## 3. A 档：普通检测集（仅 bbox，需补标四角才能训 Pose）

| 数据集 | 规模 | 格式 | 获取 | 用途 |
|--------|------|------|------|------|
| **SCAU-RM-NAV/RM2023_Radar_Dataset** | 车 53796 + 装甲板 31001 | YOLO / 上交格式 | 百度云 提取码 `4xe7`(车) / `zvet`(装甲板) | 最大最全底料，预训练后补标四角 |
| **YNU-RMOD**（Buming-O / houhongyi/RM-DATASET） | 57111（裁剪 416） | YOLO + 旋转矩形 | GitHub | 含 armor_red/blue/grey，自带标注工具 |
| **LibreYOLO/robomasters-285km** | 1K–10K | roboflow | HuggingFace | 小集 9 类，用于快速验证 pipeline |
| **DJI ROCO 官方** | 大 | COCO / VOC | 大疆官网 | 俯拍视角、噪声多，与机器人视角 gap 大，仅参考 |

## 4. B 档：带关键点的 Pose / 四点集（推荐直接起步）

| 数据集 | 规模 | 关键点 | 标注顺序 | 获取 |
|--------|------|--------|---------|------|
| **xieyaowei/RM-Armor-Detect**（北科大 Reborn RM2024） | — | 4（灯条四角） | 左上→左下→右下→右上（**需转 A 序**） | GitHub |
| **zRzRzRzRzRzRzR/YOLO-of-RoboMaster-Keypoints-Detection-2023**（XJTLU） | 2000 场地图 | 4 | — | 百度云 提取码 `XPGM` |
| **White8848/yolov8_armor_detector** | — | 4 | — | GitHub（含现成 `armor-four-points.yaml` / `train.py` / `export.py`） |
| **HaoqinHong/GKD-RoboMaster-Five-Point-Dataset** | — | 5（灯条两端+中心） | — | GitHub |
| **sjtu-robomaster-team/yolo-application-eztutorial** | — | 4 | — | 网页教程（RM-keypoint-4-9-Oplus） |
| gitee `yizhi12345/armor-label` | — | 4（工具） | 可自定义 | Gitee 标注工具，支持 pose 导出 |
| gitee `yizhi12345/bloodbar` | — | 3（C++ 推理参考） | — | Gitee YOLOv12-pose 血条检测 |

## 5. 三个必须对齐的坑

1. **关键点定义**：公开四点集有的标"灯条四角"、有的标"装甲板平面四角"。PnP 需要的是**装甲板平面四角（矩形四顶点）**，标注时务必标平面四角，否则解算出来的位姿会偏。
2. **类体系**：公开集多用 14 类（红蓝分开设类）；本项目 `tasks/auto_aim/armor.hpp` 是 **9 类**（颜色靠灯条判断、不在类里）。用公开集训练前需把标签重映射到 9 类。
3. **关键点顺序（已锁定为 A 序）**：已读 `solver.cpp` / `armor.hpp` / `armor.cpp` 确认三方一致 = **左上→右上→右下→左下（顺时针）**。YOLO11-Pose 标注必须按此顺序（kpt0=左上 … kpt3=左下），重写的 `parse()` 会严格按此解析后喂给 `solvePnP`。公开集（北科大 Reborn 等）多用"左上→左下→右下→右上"，需转换脚本重排。

## 6. 推荐起步路径

1. 下载 **White8848** 或 **XJTLU** 的**四点数据**作为种子集（已有四角标注，省去补标）。
2. 按 `data/armor_pose.yaml` 的约定（4 关键点 A 序 + 9 类）整理标签，必要时用转换脚本统一顺序/类数。
3. `yolo train ...` 训 YOLO11n-pose → 导出 ONNX(640) → 在 Jetson 上用 `trtexec` 构建 `.engine`。
4. 自己补采**实车海康视角**数据增强（公开集多为第三方/俯视视角，与机器人平视视角存在 gap）。

## 7. 已确认约定 / 待补充

- [x] **关键点顺序 = 左上→右上→右下→左下（顺时针 A 序）**：由 `solver` 3D 点 + `armor.points` 注释 + `armor.cpp` 索引三方锁死，已无需选择。
- [x] **类体系 = 沿用本项目 9 类**（颜色靠灯条判断）：公开集 14 类需重映射到 9 类。
- [ ] 实际数据落盘路径（下载 / 采集后放哪，建议 `data/` 或 `C:/Projects/workplace/`）。
