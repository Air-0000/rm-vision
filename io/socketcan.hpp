/**
 * @file socketcan.hpp
 * @brief Linux SocketCAN 通信实现（仅头文件）
 * @details 在 Linux 下通过 SocketCAN 协议与 RoboMaster C 板进行 CAN 总线通信。
 *          提供 CAN 帧的发送、接收（epoll 事件驱动）、以及自动重连功能。
 *
 * 设计特点：
 *   1. 接收线程：epoll 事件驱动，10μs 轮询
 *   2. 守护线程：每秒检查连接状态，断开时自动重连
 *   3. 接收回调：通过 std::function 注入外部处理逻辑
 *
 * @note 仅在 Linux (aarch64/x86_64) 下可用，依赖 Linux CAN 套接字。
 *       在 Windows 上编译会直接报错（<linux/can.h> 不存在）。
 *
 * @see cboard.hpp CBoard 类（CAN 通信的上层封装）
 */

#ifndef IO__SOCKETCAN_HPP
#define IO__SOCKETCAN_HPP

#include <linux/can.h>
#include <net/if.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>

#include "tools/logger.hpp"

using namespace std::chrono_literals;

/** @brief epoll 一次最多处理的事件数 */
constexpr int MAX_EVENTS = 10;

namespace io
{

/**
 * @brief SocketCAN 通信类
 * @details 封装 Linux SocketCAN 套接字操作，提供自动重连和事件驱动的接收。
 *
 * 用法：
 * @code
 *   SocketCAN can("can0", [](const can_frame & frame) {
 *       // 处理接收到的 CAN 帧
 *   });
 *   can.write(&frame);  // 发送
 * @endcode
 */
class SocketCAN
{
public:
  /**
   * @brief 构造函数，打开 CAN 接口并启动接收/守护线程
   * @param[in] interface   CAN 接口名（如 "can0"）
   * @param[in] rx_handler  接收回调函数（会在接收线程中被调用）
   */
  SocketCAN(const std::string & interface, std::function<void(const can_frame & frame)> rx_handler)
  : interface_(interface),
    socket_fd_(-1),
    epoll_fd_(-1),
    rx_handler_(rx_handler),
    quit_(false),
    ok_(false)
  {
    try_open();

    // 守护线程：每秒检查连接状态，断开时自动重连
    daemon_thread_ = std::thread{[this] {
      while (!quit_) {
        std::this_thread::sleep_for(100ms);

        if (ok_) continue;

        if (read_thread_.joinable()) read_thread_.join();

        close();
        try_open();
      }
    }};
  }

  /**
   * @brief 析构函数，停止线程并关闭套接字
   */
  ~SocketCAN()
  {
    quit_ = true;
    if (daemon_thread_.joinable()) daemon_thread_.join();
    if (read_thread_.joinable()) read_thread_.join();
    close();
    tools::logger()->info("SocketCAN destructed.");
  }

  /**
   * @brief 发送 CAN 帧
   * @param[in] frame 要发送的 CAN 帧
   * @throws std::runtime_error 如果 write() 系统调用失败
   */
  void write(can_frame * frame) const
  {
    if (::write(socket_fd_, frame, sizeof(can_frame)) == -1)
      throw std::runtime_error("Unable to write!");
  }

private:
  std::string interface_;                                  ///< CAN 接口名
  int socket_fd_;                                          ///< CAN 套接字文件描述符
  int epoll_fd_;                                           ///< epoll 文件描述符
  bool quit_;                                              ///< 退出标志
  bool ok_;                                                ///< 连接状态标志
  std::thread read_thread_;                                ///< 接收线程
  std::thread daemon_thread_;                              ///< 守护线程
  can_frame frame_;                                        ///< 接收缓冲区
  epoll_event events_[MAX_EVENTS];                         ///< epoll 事件缓冲区
  std::function<void(const can_frame & frame)> rx_handler_;  ///< 接收回调

  /**
   * @brief 打开 CAN 接口
   * @details 创建 CAN 套接字，绑定到指定接口，设置 epoll，启动接收线程。
   * @throws std::runtime_error 如果套接字创建/绑定/epoll/线程启动失败
   */
  void open()
  {
    socket_fd_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (socket_fd_ < 0) throw std::runtime_error("Error opening socket!");

    ifreq ifr;
    std::strncpy(ifr.ifr_name, interface_.c_str(), IFNAMSIZ - 1);
    if (ioctl(socket_fd_, SIOCGIFINDEX, &ifr) < 0)
      throw std::runtime_error("Error getting interface index!");

    sockaddr_can addr;
    std::memset(&addr, 0, sizeof(sockaddr_can));
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;
    if (bind(socket_fd_, (sockaddr *)&addr, sizeof(sockaddr_can)) < 0) {
      ::close(socket_fd_);
      throw std::runtime_error("Error binding socket to interface!");
    }

    epoll_event ev;
    epoll_fd_ = epoll_create1(0);
    if (epoll_fd_ == -1) throw std::runtime_error("Error creating epoll file descriptor!");

    ev.events = EPOLLIN;
    ev.data.fd = socket_fd_;
    if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, ev.data.fd, &ev))
      throw std::runtime_error("Error adding socket to epoll file descriptor!");

    // 接收线程
    read_thread_ = std::thread([this]() {
      ok_ = true;
      while (!quit_) {
        std::this_thread::sleep_for(10us);

        try {
          read();
        } catch (const std::exception & e) {
          tools::logger()->warn("SocketCAN::read() failed: {}", e.what());
          ok_ = false;
          break;
        }
      }
    });

    tools::logger()->info("SocketCAN opened.");
  }

  /**
   * @brief 尝试打开 CAN 接口（不抛异常）
   * @details 如果 open() 抛出异常，仅记录警告不中断程序。
   */
  void try_open()
  {
    try {
      open();
    } catch (const std::exception & e) {
      tools::logger()->warn("SocketCAN::open() failed: {}", e.what());
    }
  }

  /**
   * @brief 读取 CAN 帧（epoll 等待）
   * @details 使用 epoll_wait() 等待 CAN 数据到达，超时 2ms。
   * @throws std::runtime_error 如果 epoll_wait/recv 失败
   */
  void read()
  {
    int num_events = epoll_wait(epoll_fd_, events_, MAX_EVENTS, 2);
    if (num_events == -1) throw std::runtime_error("Error wating for events!");

    for (int i = 0; i < num_events; i++) {
      ssize_t num_bytes = recv(socket_fd_, &frame_, sizeof(can_frame), MSG_DONTWAIT);
      if (num_bytes == -1) throw std::runtime_error("Error reading from SocketCAN!");

      rx_handler_(frame_);
    }
  }

  /**
   * @brief 关闭 CAN 接口的套接字和 epoll 描述符
   */
  void close()
  {
    if (socket_fd_ == -1) return;
    epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, socket_fd_, NULL);
    ::close(epoll_fd_);
    ::close(socket_fd_);
  }
};

}  // namespace io

#endif  // IO__SOCKETCAN_HPP
