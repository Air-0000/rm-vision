/**
 * @file quintic_planner.hpp
 * @brief 五次多项式显式轨迹规划器（替代 TinyMPC 方案）
 * @details 本文件属于 auto_aim 模块的决策子模块，实现了基于五次多项式的
 *          自瞄轨迹规划器。与 Planner（TinyMPC）使用相同的 Plan 接口，
 *          但不依赖任何第三方求解器，计算耗时约 150μs。
 *
 * 设计思路：
 *   将轨迹分为"跟随段"和"过渡段"：
 *   - 跟随段：完全重合射击轨迹（零误差），云台只需跟随
 *   - 过渡段：装甲板切换时，用五次多项式生成 C2 连续的平滑过渡
 *
 * 五次多项式 s(t) = a₀ + a₁t + a₂t² + a₃t³ + a₄t⁴ + a₅t⁵
 *   可以保证位置、速度、加速度连续（C2 连续）。
 *   通过自动增大过渡时间保证加速度不超过 max_acc。
 *
 * @note 与 Planner(MPC) 的接口完全兼容，可直接替换。
 */

#ifndef AUTO_AIM__QUINTIC_PLANNER_HPP
#define AUTO_AIM__QUINTIC_PLANNER_HPP

#include <Eigen/Dense>
#include <list>
#include <optional>
#include <vector>

#include "tasks/auto_aim/target.hpp"

namespace auto_aim
{

constexpr double DT_Q = 0.01;           // 时间步长（秒），与 MPC 版本一致
constexpr int HALF_HORIZON_Q = 50;      // 半时域
constexpr int HORIZON_Q = 100;          // 时域步数 = 1 秒
constexpr double JUMP_THRESH = 0.08;    // 装甲板切换跳变检测阈值（rad/step）

using QuinticTrajectory = Eigen::Matrix<double, 4, HORIZON_Q>;  // yaw,yaw_vel,pitch,pitch_vel

/**
 * @brief 五次多项式显式轨迹规划器
 * @details 核心逻辑：
 *          1. get_trajectory() 生成射击参考轨迹（含装甲板切换跳变）
 *          2. detect_jumps() 检测跳变点
 *          3. 对每组跳变生成五次多项式过渡段
 *          4. plan() 返回优化后的 yaw/pitch/速度/加速度 和开火决定
 *
 * 与 TinyMPC 方案的关键区别：
 *          - 过渡段以外完全重合射击轨迹（MPC 会全局偏离）
 *          - 过渡段用公式直接计算（MPC 用 QP 数值求解）
 *          - 确定性输出，相同输入总是相同结果
 */
class QuinticPlanner
{
public:
  Eigen::Vector4d debug_xyza;  ///< 调试用：当前瞄准点信息

  /**
   * @brief 构造函数
   * @param[in] config_path YAML 配置路径（读取 yaw/pitch_offset, fire_thresh, max_acc 等）
   */
  explicit QuinticPlanner(const std::string & config_path);

  /**
   * @brief 轨迹规划（步骤 4-1：计算最优云台轨迹）
   * @param[in] target 当前 EKF 跟踪到的目标
   * @param[in] bullet_speed 子弹速度（m/s）
   * @return 规划结果（含 yaw/pitch 角速度加速度 + 开火信号）
   */
  Plan plan(Target target, double bullet_speed);

  /**
   * @brief 带可选目标的规划（无目标时返回空控制）
   * @param[in] target 可选目标
   * @param[in] bullet_speed 子弹速度
   * @return 规划结果
   */
  Plan plan(std::optional<Target> target, double bullet_speed);

private:
  // ---------- 配置参数 ----------
  double yaw_offset_;
  double pitch_offset_;
  double fire_thresh_;
  double max_yaw_acc_;
  double max_pitch_acc_;
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;

  // ---------- 核心方法 ----------

  /**
   * @brief 计算瞄准角度（yaw + pitch）
   * @param[in] target 目标（已预测到目标时刻）
   * @param[in] bullet_speed 子弹速度
   * @return [yaw, pitch] in rad
   */
  Eigen::Matrix<double, 2, 1> aim(const Target & target, double bullet_speed);

  /**
   * @brief 生成射击参考轨迹（含装甲板切换跳变）
   * @param[in] target 目标
   * @param[in] yaw0 云台初始 yaw
   * @param[in] bullet_speed 子弹速度
   * @return 4×HORIZON_Q 轨迹矩阵
   */
  QuinticTrajectory get_trajectory(Target & target, double yaw0, double bullet_speed);

  /**
   * @brief 检测轨迹中的跳变点（装甲板切换位置）
   * @param[in] traj 参考轨迹
   * @return 跳变点的列索引列表
   */
  std::vector<int> detect_jumps(const QuinticTrajectory & traj) const;

  /**
   * @brief 用五次多项式平滑跳变段
   * @param[in/out] traj 被修改的轨迹（跳变段被平滑覆盖）
   * @param[in] jump_indices 检测到的跳变点列表
   * @param[in] max_acc 最大允许加速度
   */
  void smooth_jumps(QuinticTrajectory & traj, const std::vector<int> & jump_indices, double max_acc) const;

  /**
   * @brief 解算五次多项式系数
   * @param[in] p0,v0,a0 起始位置、速度、加速度
   * @param[in] p1,v1,a1 终点位置、速度、加速度
   * @param[in] T 过渡时间
   * @param[out] coeffs 6 个系数 [a0..a5]
   */
  static void solve_quintic(
    double p0, double v0, double a0,
    double p1, double v1, double a1, double T,
    double coeffs[6]);

  /**
   * @brief 计算五次多项式在时间 t 处的值
   * @param[in] coeffs 6 个系数
   * @param[in] t 时间（0 ≤ t ≤ T）
   * @param[out] pos 位置
   * @param[out] vel 速度
   * @param[out] acc 加速度
   */
  static void eval_quintic(const double coeffs[6], double t, double & pos, double & vel, double & acc);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__QUINTIC_PLANNER_HPP
