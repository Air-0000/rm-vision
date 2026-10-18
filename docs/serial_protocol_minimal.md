# 串口通信帧协议（精简版，给电控）

> 完整版（含注释）见同目录 `serial_protocol.md`
> 对应 C++ 代码：`io/cboard_serial.hpp`、`io/cboard.hpp`

---

## 物理层

| 参数 | 值 |
|------|----|
| 波特率 | 115200 |
| 数据位 | 8 |
| 停止位 | 1 |
| 校验位 | 无 |
| 字节序 | **大端（Big-Endian）** |

---

## 三种帧总览

| 方向 | 类型 | 总长 | 说明 |
|------|------|------|------|
| 下位机→上位机 | `0x01` QUAT | **9 B** | IMU 四元数 |
| 下位机→上位机 | `0x02` STATUS | **4 B** | 弹速 + 模式 |
| 上位机→下位机 | `0x03` COMMAND | **9 B** | yaw/pitch + 击发 |

> **上位机上电阻塞等待首帧 `0x01`，C 板上电后尽快持续发送。**

---

## 0x01 QUAT（下位机→上位机，9 字节）

```
byte0   byte1~2   byte3~4   byte5~6   byte7~8
0x01    x(int16)  y(int16)  z(int16)  w(int16)
```

- 编码：`qx = x / 10000.0`，四元数顺序 **(w, x, y, z)**（w 在最后！）
- 发送前先归一化，`(x²+y²+z²+w²)` 应 ≈ 1e8
- 发送频率 ≥ 100Hz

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

## 0x02 STATUS（下位机→上位机，4 字节）

```
byte0   byte1             byte2        byte3
0x02    speed(uint8)      mode(uint8)  shoot_mode(uint8)
```

- `speed`：子弹速度 = 值 × 0.1 m/s（0=未知，上位机用 23m/s 兜底）
- `mode`：

  | 值 | 含义 |
  |----|------|
  | 0 | idle（空闲） |
  | 1 | auto_aim（自瞄） |
  | 2 | small_buff（小符） |
  | 3 | big_buff（大符） |
  | 4 | outpost（前哨站） |

- `shoot_mode`：

  | 值 | 含义 |
  |----|------|
  | 0 | left_shoot |
  | 1 | right_shoot |
  | 2 | both_shoot |

```c
void send_status(float bullet_speed_mps, uint8_t mode, uint8_t shoot_mode) {
    uint8_t buf[4] = {0x02,
        (uint8_t)(bullet_speed_mps * 10.0f),
        mode, shoot_mode};
    serial_write(buf, 4);
}
```

---

## 0x03 COMMAND（上位机→下位机，9 字节）

```
byte0   byte1          byte2~3    byte4~5    byte6~7    byte8
0x03    flags(uint8)   yaw(int16) pitch(int16) dist(int16)  checksum(uint8)
```

- `flags`：
  - `bit0 (0x01)` = control：1=接管云台，0=释放控制权
  - `bit1 (0x02)` = shoot：1=开火，0=停火
  - 例：`0x03`=接管+开火，`0x01`=接管但不开火，`0x00`=释放
- `yaw` / `pitch`：目标角 = 值 / 10000.0 弧度。pitch 抬头为正。
- `dist`：水平距离(米)×1e4，步兵恒为 0，忽略即可。
- `checksum`：**byte0~byte7 的 XOR 异或**。下位机收到后校验，错帧丢弃。

```c
int16_t be16(const uint8_t *p) { return (int16_t)((p[0]<<8) | p[1]); }

void on_command(const uint8_t buf[9]) {
    uint8_t cs = 0;
    for (int i = 0; i < 8; i++) cs ^= buf[i];
    if (cs != buf[8]) return;           // 校验失败
    if (buf[0] != 0x03) return;         // 不是 0x03

    bool control = buf[1] & 0x01;
    bool shoot   = buf[1] & 0x02;
    float yaw   = be16(&buf[2]) / 10000.0f;
    float pitch = be16(&buf[4]) / 10000.0f;
    float dist  = be16(&buf[6]) / 10000.0f;  // 步兵忽略

    if (control) gimbal_set_target(yaw, pitch);
    if (shoot)   trigger_fire();
}
```

---

## 对接要点

1. 串口 115200/8N1/无流控，大端。
2. 上电即发 `0x01`（≥100Hz），四元数先归一化、**(w,x,y,z)** 顺序、×1e4 编码为 int16。
3. 定期发 `0x02`：弹速×0.1，mode/shoot_mode 用上表枚举值。
4. 能解析 `0x03`：XOR 校验 → 解 flags/yaw/pitch/dist → 驱动云台 + 击发。
5. `yaw/pitch` 正方向对齐 IMU 四元数系，不一致则在固件取反。
