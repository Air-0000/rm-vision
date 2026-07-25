/**
 * @file planner.hpp
 * @brief 云台轨迹规划器（TinyMPC 模型预测控制）
 * @details 本文件属于 auto_aim 模块的决策子模块，实现了基于 TinyMPC
 *          的云台运动轨迹规划。根据目标状态（位置/速度/姿态）和子弹速度，
 *          预测弹道飞行时间，生成云台的 yaw/pitch 参考轨迹，并通过
 *          TinyMPC 求解最优控制序列。
 *
 * 管线位置：步骤 5-6（瞄准决策），Planer::plan() 在 Aimer 决策后调用
 *          生成云台控制指令。
 *
 * 设计思路（TinyMPC MPC）：
 *   1. 根据目标预测位置计算弹道飞行时间
 *   2. 在 HORIZON = 100 步（=1s @10ms步长）上生成参考轨迹
 *   3. 分别对 yaw 和 pitch 两个通道独立求解 TinyMPC
 *   4. 输出第 HALF_HORIZON=50 步（=500ms后）的控制量
 *
 * @note 与 QuinticPlanner（显式规划器）接口兼容，可通过配置切换。
 *
 * @see quintic_planner.hpp 显式五次多项式规划器（无第三方依赖）
 * @see tinympc/ TinyMPC 求解器源码
 */

#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <list>
#include <optional>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{

/** @brief TinyMPC 离散时间步长（10ms） */
constexpr double DT = 0.01;

/** @brief 半预测步数（50步 = 0.5s） */
constexpr int HALF_HORIZON = 50;

/** @brief 总预测步数（100步 = 1s） */
constexpr int HORIZON = HALF_HORIZON * 2;

/**
 * @brief 轨迹矩阵类型（yaw, yaw_vel, pitch, pitch_vel）
 * @details 4行 × HORIZON 列，每列代表一个时间步的期望状态。
 */
using Trajectory = Eigen::Matrix<double, 4, HORIZON>;

/**
 * @brief 云台控制指令结构体
 * @details 包含是否控制、是否击发、以及 yaw/pitch 的目标位置/速度/加速度。
 */
struct Plan
{
  bool control;         ///< 是否使能云台控制
  bool fire;            ///< 是否击发
  float target_yaw;     ///< 目标 yaw 角（弧度）
  float target_pitch;   ///< 目标 pitch 角（弧度）
  float yaw;            ///< 输出 yaw 角（弧度）
  float yaw_vel;        ///< 输出 yaw 角速度（rad/s）
  float yaw_acc;        ///< 输出 yaw 角加速度（rad/s²）
  float pitch;          ///< 输出 pitch 角（弧度）
  float pitch_vel;      ///< 输出 pitch 角速度（rad/s）
  float pitch_acc;      ///< 输出 pitch 角加速度（rad/s²）
};

/**
 * @brief 云台轨迹规划器（TinyMPC）
 * @details 使用 TinyMPC 求解器对 yaw/pitch 两个通道独立进行
 *          模型预测控制，输出平滑且加速度受限的云台控制指令。
 *
 * 规划步骤：
 *   1. 弹道飞行时间预测（基于 Target 最近的装甲板距离）
 *   2. 生成 HORIZON 步长的参考轨迹（由 aim() 和 get_trajectory() 完成）
 *   3. TinyMPC 求解 yaw 通道
 *   4. TinyMPC 求解 pitch 通道
 *   5. 取第 HALF_HORIZON 步的输出作为最终指令
 */
class Planner
{
public:
  Eigen::Vector4d debug_xyza;  ///< 调试用：最近装甲板的 (x, y, z, yaw)

  /**
   * @brief 构造函数
   * @param[in] config_path YAML 配置文件路径
   * @throws 如果配置缺少必要字段
   */
  Planner(const std::string & config_path);

  /**
   * @brief 规划云台轨迹
   * @param[in] target 目标状态
   * @param[in] bullet_speed 子弹速度（m/s）
   * @return 云台控制指令
   */
  Plan plan(Target target, double bullet_speed);

  /**
   * @brief 规划云台轨迹（带可选目标和延迟补偿）
   * @param[in] target 可选目标状态
   * @param[in] bullet_speed 子弹速度（m/s）
   * @return 云台控制指令（无目标时返回 control=false）
   * @details 根据目标旋转速度选择延迟时间（高/低速模式），
   *          预测未来状态后再调用 plan(Target, double)。
   */
  Plan plan(std::optional<Target> target, double bullet_speed);

private:
  // ── 配置参数 ──
  double yaw_offset_;                ///< yaw 角度补偿（弧度）
  double pitch_offset_;              ///< pitch 角度补偿（弧度）
  double fire_thresh_;               ///< 击发阈值（弧度）
  double low_speed_delay_time_;      ///< 低速模式延迟时间（秒）
  double high_speed_delay_time_;     ///< 高速模式延迟时间（秒）
  double decision_speed_;            ///< 高/低速判断阈值（rad/s）

  // ── TinyMPC 求解器指针 ──
  TinySolver * yaw_solver_;         ///< yaw 通道 MPC 求解器
  TinySolver * pitch_solver_;       ///< pitch 通道 MPC 求解器

  /**
   * @brief 初始化 yaw 通道 TinyMPC 求解器
   * @param[in] config_path YAML 配置路径
   */
  void setup_yaw_solver(const std::string & config_path);

  /**
   * @brief 初始化 pitch 通道 TinyMPC 求解器
   * @param[in] config_path YAML 配置路径
   */
  void setup_pitch_solver(const std::string & config_path);

  /**
   * @brief 计算目标瞄准角度（不考虑时间超前）
   * @param[in] target 目标状态
   * @param[in] bullet_speed 子弹速度（m/s）
   * @return (yaw, pitch) 瞄准角度
   * @throws std::runtime_error 如果弹道不可解
   */
  Eigen::Matrix<double, 2, 1> aim(const Target & target, double bullet_speed);

  /**
   * @brief 生成 HORIZON 步长的参考轨迹
   * @param[in/out] target 目标（调用中会对目标进行前向预测）
   * @param[in] yaw0 基准 yaw 角
   * @param[in] bullet_speed 子弹速度（m/s）
   * @return 参考轨迹矩阵（yaw, yaw_vel, pitch, pitch_vel）
   */
  Trajectory get_trajectory(Target & target, double yaw0, double bullet_speed);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP
