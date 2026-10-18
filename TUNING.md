# 调参指南 — standard 自瞄系统
# ==============================
# 本文档列出 jetson_standard.yaml 中所有可调参数及其作用。
# 按"先调大方向再调细节"的顺序排列。

## 一、检测参数（先调这个，确保能检测到装甲板）

| 参数 | 默认值 | 作用 | 调大 | 调小 |
|:-----|:------:|:----|:---:|:---:|
| `min_confidence` | 0.8 | 检测置信度阈值 | 误检减少，漏检增加 | 漏检减少，误检增加 |
| `use_roi` | false | 是否启用 ROI 区域（只检测图像中心区域） | — | — |
| `roi` | 420,50,600,600 | ROI 区域 (x, y, w, h) | 检测范围变大 | 检测范围变小 |

**首次调试建议**：`min_confidence` 先降到 0.5，确认能检测到装甲板后逐步提升。

---

## 二、跟踪参数（EKF 响应速度）

| 参数 | 默认值 | 作用 |
|:-----|:------:|:------|
| `min_detect_count` | 5 | 连续检测到 N 帧后才确认目标（防误检） |
| `max_temp_lost_count` | 15 | 目标丢失 N 帧后放弃跟踪 |
| `max_targets` | 3 | 同时跟踪的最大目标数 |

**调参逻辑**：
- 目标频繁丢失 → 调大 `max_temp_lost_count`
- 跟踪响应慢 → 调小 `min_detect_count`
- 前哨站（固定建筑）→ `outpost_max_temp_lost_count` 设大（默认 75）

---

## 三、瞄准参数（云台响应 + 弹道）

| 参数 | 默认值 | 作用 |
|:-----|:------:|:------|
| `yaw_offset` | 2.0° | 枪管与光心的水平偏差校准 |
| `pitch_offset` | 6.5° | 枪管与光心的垂直偏差校准 |
| `decision_speed` | 7 rad/s | 判断目标是否在转陀螺的角速度阈值 |
| `high_speed_delay_time` | 0.0s | 高速模式下决策延迟补偿 |
| `low_speed_delay_time` | 0.0s | 低速模式下决策延迟补偿 |

### 校准 yaw_offset / pitch_offset（实弹校准）

```
1. 在 3m 处固定一个装甲板靶子
2. 启动自瞄，观察云台瞄准位置
3. 如果弹着点偏右 → 增加 yaw_offset
4. 如果弹着点偏左 → 减少 yaw_offset
5. 如果弹着点偏低 → 增加 pitch_offset
6. 如果弹着点偏高 → 减少 pitch_offset
```

---

## 四、通信参数

| 参数 | 默认值 | 说明 |
|:-----|:------:|:------|
| `serial_port` | /dev/ttyACM0 | 串口设备路径（插上 C 板后 `ls /dev/ttyACM*` 查看）|
| `baudrate` | 115200 | 串口波特率（需与 STM32 固件一致） |

---

## 五、标定参数（相机）

| 参数 | 说明 |
|:-----|:------|
| `camera_matrix` | 相机内参 [fx, 0, cx; 0, fy, cy; 0, 0, 1] |
| `distort_coeffs` | 畸变系数 [k1, k2, p1, p2, k3] |
| `R_camera2gimbal` | 相机→云台旋转矩阵（手眼标定结果）|
| `t_camera2gimbal` | 相机→云台平移向量（手眼标定结果）|

**注意**：换了相机或拆装了相机支架后必须重新标定。  
标定工具在 `calibration/` 目录下。

---

## 六、常见问题

### Q: 编译找不到 TensorRT
A: 确认 JetPack 已安装：`sudo apt install nvidia-jetpack`

### Q: 串口打不开
A: 1. `ls /dev/ttyACM*` 确认设备存在
   2. `sudo chmod 666 /dev/ttyACM0` 或把用户加入 dialout 组
   3. `sudo usermod -a -G dialout $USER` 然后重新登录

### Q: 不出图
A: 1. `lsusb | grep Hik` 确认相机 USB 连接
   2. `v4l2-ctl --list-devices` 查看摄像头设备
   3. 检查 config 中 `camera_name` 是否匹配
