// ============================================================================
// @file main.cpp
// @brief 步兵/英雄自瞄系统主程序
// @details 这是 RoboMaster 步兵/英雄兵种的完整自瞄管线。
//          单线程同步处理，适合初学者部署和调参。
//
// ## 部署要求
//   - 硬件: Jetson Orin + 海康工业相机 + STM32 C 板（串口）
//   - 软件: TensorRT (JetPack) + OpenCV + Eigen3 + fmt + spdlog + yaml-cpp
//   - 模型: YOLO11n-pose TensorRT engine (.engine 文件)
//   - 配置: configs/jetson_standard.yaml
//
// ## 管线总览
//   每帧执行以下步骤，串行完成：
//
//   ① camera.read()      采集一帧图像 + 记录时间戳
//      ↓
//   ② cboard.imu_at()    获取与图像时间对齐的云台姿态（SLERP 插值）
//      ↓
//   ③ solver.update()    更新坐标系变换矩阵（云台→世界）
//      ↓
//   ④ yolo.detect()      TensorRT 推理 → 检测装甲板框 + 4个关键点
//      ↓
//   ⑤ tracker.track()    PnP 解算 → 匈牙利匹配 → EKF 更新 → 多目标管理
//      ↓
//   ⑥ aimer.aim()/QuinticPlanner.plan()  弹道解算/平滑 → 生成云台指令
//      ↓
//   ⑦ cboard.send()      通过串口下发 yaw/pitch/shoot 指令
//
// ## 首次部署
//   1. 确认 configs/jetson_standard.yaml 中的 camera_matrix 和串口配置正确
//   2. 运行 ./standard configs/jetson_standard.yaml
//   3. 观察终端输出和调试窗口，确认装甲板能被检测和跟踪
//   4. 调参: yaw_offset/pitch_offset（机械零位）、EKF 参数（跟踪响应速度）
//
// @note 全程使用 TensorRT 推理，不支持 OpenVINO 或 OpenCV DNN 后端。
//       通信使用 USB 虚拟串口，设备节点在 config 的 serial_port 配置。
// ============================================================================

// ============================================================
// C++ 标准库 / 第三方库头文件
// ============================================================
#include <fmt/core.h>            // 格式化字符串（类似 Python 的 f-string）
#include <chrono>                // 时间库（steady_clock 用于高精度计时）
using namespace std::chrono_literals;  // 启用 1ms / 1s 等字面量（如 cboard.imu_at(t - 1ms)）
#include <functional>            // std::function（QuinticPlanner 回调）
#include <nlohmann/json.hpp>     // JSON 库（用于 PlotJuggler 数据可视化）
#include <optional>              // std::optional（QuinticPlanner 可选目标）
#include <opencv2/opencv.hpp>    // OpenCV（图像处理、PnP、投影）
#include <yaml-cpp/yaml.h>       // 读取 use_quintic_planner 配置开关

// ============================================================
// 项目内部头文件
// ============================================================
// ── IO 层 ──
#include "io/camera.hpp"         // 相机工厂类（海康工业相机）
#include "io/cboard.hpp"         // C 板通信（串口，接收 IMU/发送指令）

// ── 自瞄核心模块 ──
#include "tasks/auto_aim/aimer.hpp"          // 瞄准决策器（弹道解算 + 目标预测）
#include "tasks/auto_aim/planner/quintic_planner.hpp"  // 五次多项式平滑轨迹规划器（可选）
#include "tasks/auto_aim/shooter.hpp"        // 击发决策器（判断是否应该开枪）
#include "tasks/auto_aim/solver.hpp"         // PnP 解算器（2D角点 → 3D位姿）
#include "tasks/auto_aim/tracker.hpp"        // EKF 跟踪器（多目标匹配 + 状态估计）
#include "tasks/auto_aim/yolo.hpp"           // YOLO 工厂类（TensorRT 推理入口）

// ── 工具模块 ──
#include "tools/exiter.hpp"                  // 退出信号监听（Ctrl+C 优雅退出）
#include "tools/logger.hpp"                  // 日志工具（基于 spdlog）
#include "tools/math_tools.hpp"              // 数学工具（角度归一化、坐标变换等）
#include "tools/plotter.hpp"                 // 调试曲线绘图（PlotJuggler UDP 协议）

// ============================================================
// 命令行参数定义
// ============================================================
// OpenCV CommandLineParser 的键定义格式：
//   "{名称 简称 | 默认值 | 说明}"
// 位置参数用 @ 前缀标记，不传参时取默认值
const std::string keys =
  "{help h usage ? |      | 输出命令行参数说明}"
  "{@config-path   | configs/jetson_standard.yaml | 位置参数，yaml 配置文件路径 }";

// ============================================================
// 主函数 —— 程序的唯一入口
// ============================================================
// 整个自瞄系统的生命周期：
//   初始化阶段（解析参数 → 创建各模块对象）
//   → 主循环阶段（持续执行 采集→检测→跟踪→瞄准→下发）
//   → 退出阶段（Ctrl+C → 析构各模块 → 程序结束）
// ============================================================
int main(int argc, char * argv[])
{
  // ============================================================
  // 阶段 1：初始化
  // ============================================================

  // ---------- 步骤 1-1：解析命令行参数 ----------
  // 用法: ./standard configs/jetson_standard.yaml
  // 第一个位置参数 = YAML 配置文件路径
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  // 如果传了 --help 或没传配置文件，打印用法并退出
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  // ---------- 步骤 1-2：创建各模块对象 ----------
  // 工具类（生命周期 = 整个程序运行期间）
  tools::Exiter exiter;        // ← 监听 Ctrl+C，exiter.exit() 检测到信号后返回 true
  tools::Plotter plotter;      // ← 通过 UDP 向 PlotJuggler 发送实时数据（调试用）

  // 硬件通信层
  io::CBoard cboard(config_path);   // ← C 板通信：接收 IMU 四元数 + 弹速，发送瞄准指令
  io::Camera camera(config_path);   // ← 工业相机：采集 1440×1080 BGR 图像 + 时间戳

  // 自瞄算法模块（每个模块对应一个独立的算法步骤）
  auto_aim::YOLO detector(config_path, false);  // ← YOLO 检测器：加载 TensorRT engine，对图像做推理
  auto_aim::Solver solver(config_path);         // ← PnP 解算器：2D 角点 → 3D 位姿（毫米级精度）
  auto_aim::Tracker tracker(config_path, solver);  // ← EKF 跟踪器：多目标匹配 + 11维状态估计
  auto_aim::Aimer aimer(config_path);           // ← 瞄准决策器：弹道解算 + 飞行时间迭代
  auto_aim::Shooter shooter(config_path);       // ← 击发决策器：判断是否在瞄准窗口内

  // ---------- 步骤 1-2b：可选的五次多项式平滑规划器 ----------
  // 通过配置 use_quintic_planner 切换：
  //   true（默认）= QuinticPlanner：Aimer::aim_point() 注入提供迎击面瞄准点，
  //                Quintic 负责 C² 连续平滑过渡，消除装甲切换硬跳变抖动。
  //   false       = 纯 Aimer 直出（弹道解算 + 飞行时间迭代）
  // 前馈量（yaw_vel/yaw_acc 等）当前丢弃（串口 0x03 帧仅含 yaw/pitch/shoot）。
  bool use_quintic = false;
  {
    auto cfg = YAML::LoadFile(config_path);
    if (cfg["use_quintic_planner"].IsDefined()) use_quintic = cfg["use_quintic_planner"].as<bool>();
  }
  std::optional<auto_aim::QuinticPlanner> planner;
  if (use_quintic) {
    planner.emplace(config_path);
    // 注入 Aimer 的瞄准点（迎击面选择 + 弹道解算）作为 Quintic 的参考点来源
    planner->set_aim_callback(
      [&aimer](const Target & t, double v) { return aimer.aim_point(t, v); });
    tools::logger()->info("[main] QuinticPlanner enabled (Aimer aim_point injected)");
  }

  // ---------- 步骤 1-3：变量声明 ----------
  // img:    当前帧的 BGR 图像（从相机读取）
  // q:      当前帧的云台姿态四元数（经过时间戳对齐）
  // t:      图像采集完成的时间戳（用于 IMU 对齐和 EKF 预测）
  cv::Mat img;
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;

  // mode / last_mode: 工作模式（idle/auto_aim/...），用于检测模式切换
  auto mode = io::Mode::idle;
  auto last_mode = io::Mode::idle;

  // ============================================================
  // 阶段 2：主循环（每帧执行一次）
  // ============================================================
  // exiter.exit() 在检测到 Ctrl+C 或程序收到 SIGINT 信号时返回 true
  // 正常情况下永远不退出，直到用户按 Ctrl+C
  while (!exiter.exit()) {

    // ============================================================
    // 步骤 ①：图像采集
    // ============================================================
    // camera.read() 阻塞等待一帧图像：
    //   img ← 1440×1080 BGR 图像（从相机硬件缓冲区读取）
    //   t   ← std::chrono::steady_clock::now()（读取完成的精确时刻）
    camera.read(img, t);

    // ============================================================
    // 步骤 ②：IMU 对齐
    // ============================================================
    // cboard.imu_at(t - 1ms) 获取与图像时间对齐的云台姿态：
    //   传入的 t 是图像读取完成的时间，IMU 数据是独立线程持续接收的
    //   t - 1ms 补偿了图像从传感器到内存的传输延迟
    //   函数内部通过 SLERP（球面线性插值）在两个最近的 IMU 帧之间插值
    //   返回 Eigen::Quaterniond q = [w, x, y, z]（单位四元数）
    q = cboard.imu_at(t - 1ms);
    mode = cboard.mode;  // 从下位机获取当前工作模式

    // ---------- 模式切换检测 ----------
    // 如果工作模式发生变化（例如遥控器切换），记录日志
    if (last_mode != mode) {
      tools::logger()->info("Switch to {}", io::MODES[mode]);
      last_mode = mode;
    }

    // ============================================================
    // 步骤 ③：坐标系更新
    // ============================================================
    // set_R_gimbal2world(q) 根据当前 IMU 四元数计算云台坐标系到世界坐标系的旋转矩阵。
    // 数学公式：
    //   R_gimbal2world = R_gimbal2imu^T * q.toRotationMatrix() * R_gimbal2imu
    // 其中 R_gimbal2imu 是云台坐标系和 IMU 坐标系之间的固定安装角度偏差。
    // 后续的 PnP 解算结果需要乘这个矩阵才能得到世界坐标系下的位置。
    solver.set_R_gimbal2world(q);

    // ============================================================
    // 步骤 ④：YOLO 检测（TensorRT 推理）
    // ============================================================
    // detector.detect(img) 执行完整的 TensorRT 推理管线：
    //   1. 预处理：letterbox 缩放 + 归一化 + BGR→RGB + NCHW 排列
    //   2. CUDA 推理：将预处理后的张量拷贝到 GPU → 执行 engine → 取回结果
    //   3. 后处理：NMS（非极大值抑制）→ 解析装甲板框 + 4个关键点坐标
    // 返回 std::list<Armor>，每个 Armor 包含：
    //   - color（红/蓝/紫）
    //   - name（1~5号/哨兵/前哨站/基地）
    //   - type（大/小装甲板）
    //   - points[4]（4个角点的像素坐标）
    //   - confidence（[0,1] 检测置信度）
    auto armors = detector.detect(img);

    // ============================================================
    // 步骤 ⑤：EKF 多目标跟踪
    // ============================================================
    // tracker.track(armors, t) 执行多目标跟踪算法：
    //   1. PnP 解算：对每个新检测到的 Armor 调用 solver.solve()，填充 3D 位姿
    //   2. 匈牙利匹配：构建 N×M 开销矩阵 → 匹配已有轨迹和新检测
    //   3. EKF 更新：匹配成功的 → EKF 更新；未匹配的 → 创建新 Target
    //   4. 目标管理：长期未匹配的 Target 自动删除
    // 返回 std::list<Target>（优先级最高的目标排在前面）
    auto targets = tracker.track(armors, t);

    // ============================================================
    // 步骤 ⑥：瞄准决策（Aimer / QuinticPlanner）
    // ============================================================
    // 两种路径二选一（由 use_quintic_planner 配置决定）：
    //   A) 传统 Aimer 直出：弹道解算 + 飞行时间迭代
    //   B) QuinticPlanner（默认）：Aimer 迎击面瞄准点 + 五次多项式 C² 平滑过渡
    io::Command command;

    if (use_quintic && planner.has_value()) {
      // —— 路径 B：五次多项式平滑轨迹 ——
      std::optional<Target> opt_target;
      if (!targets.empty()) opt_target = targets.front();
      auto plan = planner->plan(opt_target, cboard.bullet_speed);
      command.control = plan.control;
      command.yaw = plan.yaw;
      command.pitch = plan.pitch;
      command.shoot = plan.fire;
      // 注：plan 的 yaw_vel/yaw_acc/pitch_vel/pitch_acc 前馈量当前丢弃（串口不支持）
    } else {
      // —— 路径 A：传统 Aimer 直出（备用路径）——
      // aimer.aim(targets, t, bullet_speed) 计算瞄准指令：
      //   1. 选择优先级最高的目标
      //   2. 弹道解算（重力模型）：计算需要的 pitch 角度
      //   3. 飞行时间迭代：预测目标在子弹到达时的位置 → 重新解算 → 直到收敛
      //   4. 输出 Command {control, shoot, yaw, pitch, horizon_distance}
      command = aimer.aim(targets, t, cboard.bullet_speed);
    }

    // 击发决策：根据云台实际姿态(IMU 四元数→欧拉角) 与指令稳定性决定是否开火
    // gimbal_pos = 当前云台 yaw/pitch/roll（由 IMU 四元数转欧拉角得到，世界系）
    Eigen::Vector3d gimbal_pos = tools::eulers(q.toRotationMatrix(), 2, 1, 0);
    command.shoot = shooter.shoot(command, aimer, targets, gimbal_pos);

    // ============================================================
    // 步骤 ⑦：指令下发
    // ============================================================
    // cboard.send(command) 通过串口将指令下发到 STM32：
    //   - 串口模式：打包为 9 字节二进制帧（type + flags + yaw + pitch + dist + checksum）
    //   STM32 收到后解析并控制云台舵机/击发机构
    cboard.send(command);
  }

  // ============================================================
  // 阶段 3：退出
  // ============================================================
  // 用户按 Ctrl+C → exiter.exit() 返回 true → 跳出循环 → 程序返回
  // 所有模块对象的析构函数自动关闭相机、清理 CUDA 内存、关闭串口
  return 0;
}
