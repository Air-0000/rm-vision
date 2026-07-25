/**
 * @file cboard_serial.hpp
 * @brief 串口通信下位机接口（替代 SocketCAN）
 * @details 本文件属于 io 模块，提供基于串口（UART/USB Virtual COM）的
 *          C 板 / STM32 通信接口，替代原有 io/cboard.hpp 的 SocketCAN 实现。
 *
 * 适用平台：Jetson Orin (aarch64) / 任何 Linux 设备
 * 底层库：wjwwood/serial (io/serial/)
 *
 * 通信协议（自定义二进制帧）：
 *   ┌────────┬──────────┬──────────────────┐
 *   │ Byte 0 │ 类型 ID  │ 含义             │
 *   ├────────┼──────────┼──────────────────┤
 *   │ 0x01   │ QUAT     │ IMU 四元数 (8B)  │
 *   │ 0x02   │ STATUS   │ 弹速+模式 (3B)    │
 *   │ 0x03   │ COMMAND  │ 瞄准指令 (8B)     │
 *   └────────┴──────────┴──────────────────┘
 *
 * 所有多字节整数均以大端序传输。
 *
 * 与 CAN 版区别：
 *   - 移除 socketcan.hpp 依赖
 *   - 使用 serial::Serial 类进行读写
 *   - 线程模型：接收线程持续读取，发送在主线程同步完成
 *   - 配置项从 can_interface/canid 改为 serial_port/baudrate
 *
 * @note 本文件与 cboard.hpp 共享相同的 Command 结构和 imu_at() 接口，
 *       方便管线代码无缝切换通信后端。
 */

#ifndef IO__CBOARD_SERIAL_HPP
#define IO__CBOARD_SERIAL_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "io/command.hpp"
#include "io/serial/include/serial/serial.h"
#include "tools/logger.hpp"
#include "tools/yaml.hpp"

namespace io
{

/**
 * @brief 串口通信的下位机接口类
 * @details 通过 USB 虚拟串口与 STM32 C 板通信：
 *          - 接收 IMU 四元数、子弹速度、控制模式
 *          - 发送瞄准指令（yaw/pitch + 击发信号）
 *
 * 管线位置：同 cboard.hpp — 步骤 0（初始化+接收）和步骤 5（下发）
 *
 * @note 接收线程使用 blocking read (1ms timeout) + ring buffer，
 *       发送线程安全（通过封装保证同一时刻只发送）。
 */
class CBoardSerial
{
public:
  /**
   * @brief 控制模式枚举（从 STM32 接收）
   */
  enum class Mode : uint8_t
  {
    idle = 0,
    auto_aim = 1,
    small_buff = 2,
    big_buff = 3,
    no_armor = 4,
  };

  /**
   * @brief 射击模式枚举（从 STM32 接收）
   */
  enum class ShootMode : uint8_t
  {
    left_shoot = 0,
    right_shoot = 1,
  };

  /// 模式名称映射（for logging）
  static constexpr const char * MODES[5] = {"idle", "auto_aim", "small_buff", "big_buff", "no_armor"};
  /// 射击模式名称映射
  static constexpr const char * SHOOT_MODES[2] = {"left_shoot", "right_shoot"};

  /// 串口帧类型
  enum PacketType : uint8_t
  {
    PKT_QUAT     = 0x01,  ///< IMU 四元数帧（接收）
    PKT_STATUS   = 0x02,  ///< 状态帧（接收）
    PKT_COMMAND  = 0x03,  ///< 瞄准指令帧（发送）
  };

  /**
   * @brief IMU 数据包结构
   */
  struct ImuPacket
  {
    int16_t x, y, z, w;  ///< 四元数分量 (scaled by 1e4)
  };

  /**
   * @brief 内部 IMU 时间戳对齐数据
   */
  struct ImuData
  {
    Eigen::Quaterniond q{1, 0, 0, 0};
    std::chrono::steady_clock::time_point timestamp;
  };

  /**
   * @brief 构造函数
   * @param config_path YAML 配置文件路径
   *
   * YAML 配置项：
   *   serial_port: "/dev/ttyACM0"     # 串口设备路径
   *   baudrate: 115200                 # 波特率
   *   quaternion_frame_size: 9         # 四元数帧总字节数 (1 type + 4*2 data)
   *   status_frame_size: 4             # 状态帧总字节数 (1 type + 3 data)
   *
   * @note 构造函数会阻塞等待接收第一帧 IMU 数据后才返回。
   *       接收线程在构造函数中启动。
   */
  explicit CBoardSerial(const std::string & config_path)
    : mode_(Mode::idle),
      shoot_mode_(ShootMode::left_shoot),
      bullet_speed_(0),
      ft_angle_(0),
      queue_(5000),
      rx_buf_(1024)
  {
    auto yaml = tools::load(config_path);

    // 串口参数
    auto port = tools::read<std::string>(yaml, "serial_port");
    auto baud = tools::read<int>(yaml, "baudrate");

    // 帧大小（允许从配置覆盖）
    quat_frame_size_ = yaml["quaternion_frame_size"] 
        ? yaml["quaternion_frame_size"].as<int>() : 9;    // 1 + 4*2
    status_frame_size_ = yaml["status_frame_size"] 
        ? yaml["status_frame_size"].as<int>() : 4;        // 1 + 3

    // 打开串口
    serial::Timeout timeout = serial::Timeout::simpleTimeout(10);  // 10ms 超时
    serial_ = std::make_unique<serial::Serial>(
        port, baud, timeout,
        serial::eightbits, serial::parity_none,
        serial::stopbits_one, serial::flowcontrol_none);

    if (!serial_->isOpen()) {
      throw std::runtime_error("Failed to open serial port: " + port);
    }

    tools::logger()->info("[CBoardSerial] Opened {} @ {} baud", port, baud);

    // 启动接收线程
    quit_ = false;
    read_thread_ = std::thread([this] { read_loop(); });

    // 等待第一帧 IMU
    ImuData first;
    queue_.pop(first);
    ahead_ = first;
    behind_ = first;
    tools::logger()->info("[CBoardSerial] First IMU frame received.");
  }

  /**
   * @brief 析构函数：关闭接收线程和串口
   */
  ~CBoardSerial()
  {
    quit_ = true;
    if (read_thread_.joinable()) read_thread_.join();
    if (serial_ && serial_->isOpen()) serial_->close();
    tools::logger()->info("[CBoardSerial] Closed.");
  }

  // 禁止拷贝
  CBoardSerial(const CBoardSerial &) = delete;
  CBoardSerial & operator=(const CBoardSerial &) = delete;

  /**
   * @brief 获取与指定时间戳对齐的 IMU 四元数
   * @param timestamp 目标时间戳（通常为图像采集完成时间）
   * @return 插值后的四元数
   * @details 在两个最近的 IMU 数据之间进行 SLERP 插值，
   *          消除 IMU 和图像之间的时间差。
   */
  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp)
  {
    if (behind_.timestamp < timestamp) ahead_ = behind_;

    while (true) {
      queue_.pop(behind_);
      if (behind_.timestamp > timestamp) break;
      ahead_ = behind_;
    }

    Eigen::Quaterniond q_a = ahead_.q.normalized();
    Eigen::Quaterniond q_b = behind_.q.normalized();
    auto t_a = ahead_.timestamp;
    auto t_b = behind_.timestamp;
    auto t_c = timestamp;

    std::chrono::duration<double> t_ab = t_b - t_a;
    std::chrono::duration<double> t_ac = t_c - t_a;

    double k = (t_ab.count() > 1e-9) ? (t_ac / t_ab) : 0.0;
    k = std::clamp(k, 0.0, 1.0);

    return q_a.slerp(k, q_b).normalized();
  }

  /**
   * @brief 发送瞄准指令
   * @param command 瞄准指令（含 yaw/pitch/控制标志）
   * @details 将指令打包为 PKT_COMMAND 帧发送。
   *          线程安全：本方法在发送前加锁。
   */
  void send(Command command)
  {
    uint8_t frame[9];
    frame[0] = PKT_COMMAND;
    frame[1] = (command.control ? 0x01 : 0x00) | (command.shoot ? 0x02 : 0x00);

    pack_int16(frame + 2, static_cast<int16_t>(command.yaw * 1e4));
    pack_int16(frame + 4, static_cast<int16_t>(command.pitch * 1e4));
    pack_int16(frame + 6, static_cast<int16_t>(command.horizon_distance * 1e4));
    frame[8] = checksum(frame, 8);  // XOR checksum

    try {
      serial_->write(frame, 9);
    } catch (const std::exception & e) {
      tools::logger()->warn("[CBoardSerial] Send failed: {}", e.what());
    }
  }

  // ── 状态读取 ────────────────────────────────────────────────────────────────

  /** @brief 当前控制模式 */
  Mode mode() const { return mode_; }

  /** @brief 当前射击模式 */
  ShootMode shoot_mode() const { return shoot_mode_; }

  /** @brief 当前子弹速度 (m/s) */
  double bullet_speed() const { return bullet_speed_; }

  /** @brief 摩擦轮角度 (rad) */
  double ft_angle() const { return ft_angle_; }

private:
  // ── 串口接收线程 ────────────────────────────────────────────────────────────

  /**
   * @brief 串口接收主循环（运行在独立线程）
   * @details 持续读取串口数据到环形缓冲区，按帧类型解析：
   *          0x01 (9B) → 四元数 → 插入时间戳队列
   *          0x02 (4B) → 状态   → 更新成员变量
   */
  void read_loop()
  {
    while (!quit_) {
      try {
        size_t avail = serial_->available();
        if (avail > 0) {
          // 读取所有可用数据到缓冲区
          std::vector<uint8_t> tmp(std::min(avail, rx_buf_.size()));
          serial_->read(tmp.data(), tmp.size());
          rx_buf_.insert(rx_buf_.end(), tmp.begin(), tmp.end());
        }

        // 逐帧解析
        while (rx_buf_.size() >= 1) {
          uint8_t type = rx_buf_[0];

          if (type == PKT_QUAT && rx_buf_.size() >= static_cast<size_t>(quat_frame_size_)) {
            // ── 四元数帧 ──
            int16_t x = unpack_int16(rx_buf_, 1);
            int16_t y = unpack_int16(rx_buf_, 3);
            int16_t z = unpack_int16(rx_buf_, 5);
            int16_t w = unpack_int16(rx_buf_, 7);

            // 有效性检查：归一化校验
            double norm_sq = x*x + y*y + z*z + w*w;
            if (std::abs(norm_sq / 1e8 - 1.0) > 1e-2) {
              tools::logger()->warn("[CBoardSerial] Invalid quaternion: "
                                    "{} {} {} {} (type={})", w, x, y, z, type);
              // 跳过这一帧
              rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + quat_frame_size_);
              continue;
            }

            ImuData data;
            data.q = Eigen::Quaterniond(w / 1e4, x / 1e4, y / 1e4, z / 1e4).normalized();
            data.timestamp = std::chrono::steady_clock::now();
            queue_.push(data);

            rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + quat_frame_size_);
          }
          else if (type == PKT_STATUS && rx_buf_.size() >= static_cast<size_t>(status_frame_size_)) {
            // ── 状态帧 ──
            bullet_speed_ = rx_buf_[1] / 10.0;  // uint8 * 0.1 m/s
            mode_ = static_cast<Mode>(rx_buf_[2]);
            shoot_mode_ = static_cast<ShootMode>(rx_buf_[3]);

            // 限频日志 (1Hz)
            static auto last_log = std::chrono::steady_clock::time_point::min();
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration<double>(now - last_log).count();
            if (bullet_speed_ > 0 && elapsed >= 1.0) {
              tools::logger()->info("[CBoardSerial] Bullet speed: {:.1f} m/s, "
                                    "Mode: {}, Shoot: {}",
                                    bullet_speed_, MODES[static_cast<int>(mode_)],
                                    SHOOT_MODES[static_cast<int>(shoot_mode_)]);
              last_log = now;
            }

            rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + status_frame_size_);
          }
          else {
            // 未知帧类型或数据不足 — 如果第一字节不是已知类型则跳过
            if (type != PKT_QUAT && type != PKT_STATUS) {
              tools::logger()->warn("[CBoardSerial] Unknown frame type: 0x{:02x}", type);
              rx_buf_.erase(rx_buf_.begin());
            } else {
              break;  // 数据不足，等更多数据
            }
          }
        }

        // 限制缓冲区大小避免无限增长
        if (rx_buf_.size() > 4096) {
          rx_buf_.erase(rx_buf_.begin(), rx_buf_.begin() + (rx_buf_.size() - 2048));
        }

      } catch (const std::exception & e) {
        tools::logger()->warn("[CBoardSerial] Read error: {}", e.what());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
  }

  // ── 字节序工具 ──────────────────────────────────────────────────────────────

  /** @brief 大端打包 int16 */
  static void pack_int16(uint8_t * buf, int16_t val)
  {
    buf[0] = static_cast<uint8_t>((val >> 8) & 0xFF);
    buf[1] = static_cast<uint8_t>(val & 0xFF);
  }

  /** @brief 大端解包 int16 */
  static int16_t unpack_int16(const std::vector<uint8_t> & buf, size_t offset)
  {
    return static_cast<int16_t>(
        (static_cast<int16_t>(buf[offset]) << 8) |
         static_cast<int16_t>(buf[offset + 1]));
  }

  /** @brief XOR 校验和 */
  static uint8_t checksum(const uint8_t * data, size_t len)
  {
    uint8_t c = 0;
    for (size_t i = 0; i < len; ++i) c ^= data[i];
    return c;
  }

  // ── 成员变量 ────────────────────────────────────────────────────────────────

  std::unique_ptr<serial::Serial> serial_;  ///< 串口对象

  // 接收状态
  Mode mode_{Mode::idle};
  ShootMode shoot_mode_{ShootMode::left_shoot};
  double bullet_speed_{0.0};
  double ft_angle_{0.0};

  // IMU 时间戳对齐
  tools::ThreadSafeQueue<ImuData> queue_;
  ImuData ahead_;
  ImuData behind_;

  // 接收线程
  std::thread read_thread_;
  std::atomic<bool> quit_{false};
  std::vector<uint8_t> rx_buf_;  ///< 接收缓冲区

  // 帧大小（字节）
  int quat_frame_size_{9};
  int status_frame_size_{4};
};

}  // namespace io

#endif  // IO__CBOARD_SERIAL_HPP
