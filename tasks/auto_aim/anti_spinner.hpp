/**
 * @file anti_spinner.hpp
 * @brief 反陀螺模块：小陀螺目标击打窗口预测
 * @details 当目标以高速旋转（小陀螺，omega > 3 rad/s）时，
 *          装甲板周期性地朝向/背离云台。EKF 能跟踪旋转中心，
 *          但无法判断"何时装甲板正对枪口"。
 *
 *          本模块从 EKF 状态中提取角速度 omega，
 *          结合装甲板数量和当前朝向角 angle，
 *          预测下一次"开火窗口"（装甲板正对云台）的时间。
 *
 *          交龙方案核心：
 *          1. 用锁相环 (PLL) 跟踪旋转相位
 *          2. 根据相位预测最佳射击时机
 *          3. 只在预测窗口内允许击发
 *
 * @note 本模块仅作决策辅助，不修改 EKF 状态。
 */

#ifndef AUTO_AIM__ANTI_SPINNER_HPP
#define AUTO_AIM__ANTI_SPINNER_HPP

#include <chrono>
#include <cmath>
#include <optional>

namespace auto_aim
{

/**
 * @brief 反陀螺决策结果
 */
struct SpinDecision
{
  bool is_spinning;      ///< 目标是否在旋转（omega > threshold）
  double phase;          ///< 当前相位 [0, 2π)，0=装甲板正对
  double next_window_t;  ///< 到下次开火窗口的时间（秒）
  bool can_fire;         ///< 当前是否在开火窗口内
  int  best_armor_id;    ///< 当前正对云台的装甲板 ID
};

/**
 * @brief 反陀螺预测器
 * @details 基于 EKF 角速度估计值，用简单相位模型预测
 *          装甲板朝向周期，判断最佳射击时机。
 *
 *          PLL 更新公式：
 *            phase_{k+1} = phase_k + omega * dt
 *            phase_error = measure(phase) - predict(phase)
 *            phase += Kp * phase_error  （锁相）
 *
 * @note 初始化后需要至少 2 帧才能锁相。
 */
class AntiSpinner
{
public:
  /**
   * @brief 构造函数
   * @param[in] armor_num 目标装甲板数量（2 或 4）
   * @param[in] spin_threshold 判定为旋转的角速度阈值，默认 3.0 rad/s
   */
  explicit AntiSpinner(int armor_num = 4, double spin_threshold = 3.0);

  /**
   * @brief 更新旋转状态并预测（每帧调用）
   * @param[in] omega 当前估计角速度（rad/s），来自 EKF::x[7]
   * @param[in] angle 当前估计朝向角（rad），来自 EKF::x[6]
   * @param[in] dt 距上次更新的时间（秒）
   * @return 当前射击决策
   */
  SpinDecision update(double omega, double angle, double dt);

  /**
   * @brief 重置 PLL 状态（目标切换或丢失时调用）
   */
  void reset();

private:
  int armor_num_;           ///< 装甲板数量
  double spin_threshold_;   ///< 旋转判定阈值

  // ---- PLL 状态 ----
  double phase_;            ///< 锁相环相位 [0, 2π)
  double prev_omega_;       ///< 上一帧角速度
  bool   locked_;           ///< PLL 是否已锁相

  // ---- 窗口参数 ----
  double window_half_angle_;  ///< 开火窗口半角（弧度），默认 π/6 = 30°
  double kp_;                 ///< PLL 比例增益

  // ---- 装甲板 ID 映射 ----
  /**
   * @brief 根据相位计算正对云台的装甲板 ID
   * @param[in] phase 当前相位 [0, 2π)
   * @return 装甲板 ID [0, armor_num_)
   */
  int armor_id_from_phase(double phase) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__ANTI_SPINNER_HPP
