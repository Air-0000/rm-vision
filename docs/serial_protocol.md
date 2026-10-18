# 串口通信帧协议对接文档（给电控 / STM32 固件同学）

> 对应代码：`io/cboard_serial.hpp`、`io/cboard.hpp`、`io/command.hpp`
> 适用硬件：Jetson Orin NX（达妙科技载板）←USB 虚拟串口→ STM32 C 板
> 底层库：`wjwwood/serial`（随仓库 `io/serial/`，无需系统安装）

本文档把你（下位机固件）和视觉小电脑（上位机）之间的**二进制串口帧**逐字节讲清楚。
只要你的固件按这里的格式**发送 IMU/状态帧、解析指令帧**，视觉端就能直接跑通，不用改 C++。

---

## 0. 物理层参数（双方必须一致）

| 参数 | 值 |
|------|----|
| 波特率 | **115200** |
| 数据位 | 8 |
| 停止位 | 1 |
| 校验位 | 无（None） |
| 流控 | 无（None） |
| 字节序（多字节整数） | **大端（Big-Endian）** |
| 帧间 | 连续发送即可，上位机按"类型字节 + 帧长"自行切帧 |

---

## 1. 三种帧总览

| 方向 | 类型字节 | 名称 | 总长度 | 说明 |
|------|----------|------|--------|------|
| 下位机 → 上位机 | `0x01` | QUAT（IMU 四元数） | **9 B** | 云台姿态四元数 |
| 下位机 → 上位机 | `0x02` | STATUS（状态） | **4 B** | 子弹速度 + 模式 + 射击模式 |
| 上位机 → 下位机 | `0x03` | COMMAND（瞄准指令） | **9 B** | yaw/pitch/距离 + 击发标志 |

> 上位机**启动时会阻塞等待第一帧 `0x01` 才继续**。所以 C 板上电后请尽快开始持续发送 `0x01`，否则视觉程序卡在初始化。

---

## 2. 0x01 QUAT —— IMU 四元数帧（下位机发送，9 字节）

```
byte0      byte1~2      byte3~4      byte5~6      byte7~8
0x01       x(int16)     y(int16)     z(int16)     w(int16)
           大端          大端          大端          大端
```

- 编码：`qx = x / 10000.0`，`qy = y / 10000.0`，`qz = z / 10000.0`，`qw = w / 10000.0`
- **四元数顺序：(w, x, y, z)** —— 即 `w` 在最后！这是 Eigen / ROS 的约定。
  - 如果你的 IMU 算法（如 Mahony / BMI088 + 滤波）输出的是 `(x, y, z, w)`，**必须重排成 (w, x, y, z) 再发送**，否则姿态完全错。
- 发送频率建议 ≥ 100 Hz（视觉端按时间戳做 SLERP 插值对齐图像，帧率越高越准）。
- **合法性校验（上位机做）**：`(x² + y² + z² + w²)` 应 ≈ `1e8`（即归一化后平方=1，×1e8）。偏差 > 1% 的帧会被丢弃。所以请确保你发送前**先对四元数归一化**。

示例（C 伪代码）：
```c
void send_quat(float qw, float qx, float qy, float qz) {
    int16_t x = (int16_t)(qx * 10000.0f);
    int16_t y = (int16_t)(qy * 10000.0f);
    int16_t z = (int16_t)(qz * 10000.0f);
    int16_t w = (int16_t)(qw * 10000.0f);
    uint8_t buf[9] = {0x01,
        (uint8_t)(x>>8), (uint8_t)x,
        (uint8_t)(y>>8), (uint8_t)y,
        (uint8_t)(z>>8), (uint8_t)z,
        (uint8_t)(w>>8), (uint8_t)w};
    serial_write(buf, 9);
}
```

---

## 3. 0x02 STATUS —— 状态帧（下位机发送，4 字节）

```
byte0      byte1              byte2          byte3
0x02       speed(uint8)       mode(uint8)    shoot_mode(uint8)
```

- `speed`（uint8）：子弹速度，**单位 = 值 × 0.1 m/s**。范围 0~25.5 m/s。
  - 例如实测 25 m/s → 发 `0xFa`(250)。**0 表示未知**，上位机会用默认 23 m/s 兜底（不推荐，影响弹道精度，请尽量发真实测速）。
- `mode`（uint8）：工作模式，**必须和下表枚举值一致**：

  | 值 | 含义 | 说明 |
  |----|------|------|
  | 0 | `idle` | 空闲，自瞄不接管 |
  | 1 | `auto_aim` | 自瞄模式（正常打步兵/英雄） |
  | 2 | `small_buff` | 小能量机关（打符） |
  | 3 | `big_buff` | 大能量机关（打符） |
  | 4 | `outpost` | 前哨站模式 |

  > 枚举定义在 `io/cboard.hpp` 的 `io::Mode`，顺序固定如上。**改顺序会让上位机模式识别错位**。
  > 当前视觉端读到了 `mode` 但主循环暂未对每种模式做分支策略（统一按 auto_aim 处理），保留字段供你后续扩展。

- `shoot_mode`（uint8）：射击模式（哨兵双枪管用），**必须和下表一致**：

  | 值 | 含义 |
  |----|------|
  | 0 | `left_shoot`（左枪管） |
  | 1 | `right_shoot`（右枪管） |
  | 2 | `both_shoot`（双管齐射） |

  > 枚举定义在 `io/cboard.hpp` 的 `io::ShootMode`。

示例：
```c
void send_status(float bullet_speed_mps, uint8_t mode, uint8_t shoot_mode) {
    uint8_t buf[4] = {0x02,
        (uint8_t)(bullet_speed_mps * 10.0f),
        mode, shoot_mode};
    serial_write(buf, 4);
}
```

---

## 4. 0x03 COMMAND —— 瞄准指令帧（上位机发送，下位机解析，9 字节）

```
byte0   byte1        byte2~3      byte4~5      byte6~7      byte8
0x03    flags(uint8) yaw(int16)   pitch(int16) dist(int16)  checksum(uint8)
```

- `flags`（uint8）：位标志
  - `bit0 (0x01)` = `control`：自瞄接管云台。**1 = 接管，0 = 释放控制权给操作手**。
  - `bit1 (0x02)` = `shoot`：击发信号。**1 = 开火，0 = 停火**。
  - 例：`0x03` = 接管 + 开火；`0x01` = 接管但不开火；`0x00` = 释放。
- `yaw`（int16，大端）：云台 yaw 目标角，**单位 = 值 / 10000.0 弧度**。
  - 坐标系与 IMU 四元数一致（右手系，yaw 绕 z 轴）。**正方向请与你的 IMU 正方向对齐**：上位机把 `yaw` 当作"让云台转到该世界角"的目标；若你的电机正方向与 IMU 相反，请在固件里对 `yaw` 取反，使"云台实际转角 = 上位机意图"。
- `pitch`（int16，大端）：云台 pitch 目标角，**单位 = 值 / 10000.0 弧度**。抬头为正。
- `dist`（int16，大端）：水平距离（米）× 1e4。**步兵兵种恒为 0**，仅无人机（UAV）高度补偿用，忽略即可。
- `checksum`（uint8）：**byte0~byte7 的 XOR 异或**（不含自身）。下位机收到后务必校验，错帧丢弃。

解析示例（C 伪代码）：
```c
int16_t be16(const uint8_t *p) { return (int16_t)((p[0]<<8) | p[1]); }

void on_command(const uint8_t buf[9]) {
    // 1) 校验
    uint8_t cs = 0;
    for (int i = 0; i < 8; i++) cs ^= buf[i];
    if (cs != buf[8]) return;                 // 校验失败，丢弃
    if (buf[0] != 0x03) return;               // 不是指令帧

    // 2) 解标志
    bool control = buf[1] & 0x01;
    bool shoot   = buf[1] & 0x02;

    // 3) 解角度（弧度）
    float yaw   = be16(&buf[2]) / 10000.0f;
    float pitch = be16(&buf[4]) / 10000.0f;
    float dist  = be16(&buf[6]) / 10000.0f;   // 步兵忽略

    // 4) 执行：control 时把云台 PID 目标设为 (yaw, pitch)；shoot 时触发击发机构
    if (control) gimbal_set_target(yaw, pitch);
    if (shoot)   trigger_fire();
}
```

---

## 5. 对接 checklist（固件侧）

- [ ] 串口 115200 / 8N1 / 无流控，发送用**大端**。
- [ ] 上电即持续发 `0x01`（≥100Hz），四元数**先归一化**且按 **(w,x,y,z)** 顺序。
- [ ] 定期发 `0x02`：子弹速度 ×0.1 编码；`mode`/`shoot_mode` 用第 3 节枚举值。
- [ ] 能解析 `0x03`：XOR 校验 → 解 flags/yaw/pitch/dist → 驱动云台 + 击发。
- [ ] `yaw/pitch` 正方向与 IMU 四元数**一致**（不一致就在固件取反）。
- [ ] 若 C 板不是 STM32 标准 VID `0483`（如达妙载板换了 USB 芯片），用 `lsusb` 查实际 VID:PID，并同步改上位机 `scripts/deploy.sh` 里的 udev 规则。

---

## 6. 与上位机代码的对应关系（便于排查）

| 上位机位置 | 作用 |
|------------|------|
| `io/cboard_serial.hpp` `read_loop()` | 切帧、解析 0x01/0x02、XOR 校验、合法性过滤 |
| `io/cboard_serial.hpp` `send()` | 打包 0x03（flags/yaw/pitch/dist + XOR） |
| `io/cboard.hpp` `io::Mode` / `io::ShootMode` | 0x02 的 mode/shoot_mode 枚举，**顺序不可改** |
| `io/command.hpp` `Command` | 上位机每帧算出的 `{control, shoot, yaw, pitch, dist}` |
| `src/main.cpp` | `cboard.imu_at(t)` 取对齐四元数；`cboard.send(command)` 下发 |

> 调试技巧：上位机终端会打印 `[CBoard] Opened /dev/ttyACM0 @ 115200 baud` 和 `[CBoard] First IMU frame received.`。若卡在 "First IMU frame" 不打印，说明 C 板没发 0x01 或串口名不对。
