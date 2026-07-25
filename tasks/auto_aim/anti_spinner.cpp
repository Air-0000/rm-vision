/**
 * @file anti_spinner.cpp
 * @brief 反陀螺模块实现
 * @details 基于锁相环 (PLL) 跟踪旋转相位，预测开火窗口。
 *
 * 模型假设：
 *   1. 目标绕垂直轴匀速旋转（小陀螺）
 *   2. 装甲板等间隔分布（4 块每 90°，2 块每 180°）
 *   3. 装甲板正对云台时法线 yaw = 云台方位角
 *
 * PLL 锁相：
 *   测量值：装甲板在图像中的朝向（yaw 差最小的一块）
 *   预测值：相位积分
 *   误差 = 测量值 - 预测值（归一化到 [-π, π]）
 *   校正：相位 += Kp * 误差
 */

#include "anti_spinner.hpp"
#include "tools/math_tools.hpp"
#include <algorithm>

namespace auto_aim
{

AntiSpinner::AntiSpinner(int armor_num, double spin_threshold)
  : armor_num_(armor_num),
    spin_threshold_(spin_threshold),
    phase_(0.0),
    prev_omega_(0.0),
    locked_(false),
    window_half_angle_(M_PI / 6.0),  // 30°
    kp_(0.3)
{
}

SpinDecision AntiSpinner::update(double omega, double angle, double dt)
{
  SpinDecision dec{};

  // 判断是否在旋转
  dec.is_spinning = std::abs(omega) > spin_threshold_;
  if (!dec.is_spinning) {
    locked_ = false;
    dec.can_fire = true;  // 不旋转时正常射击
    dec.best_armor_id = 0;
    dec.next_window_t = 0.0;
    dec.phase = 0.0;
    return dec;
  }

  // --- PLL 相位更新 ---
  // 预测：phase += omega * dt
  phase_ += omega * dt;
  phase_ = tools::limit_rad(phase_);  // 归一化

  // 修正：用当前朝向角 angle 修正相位
  // angle 是车头朝向，对应的装甲板 0 的法线方向 = angle
  double measured_phase = tools::limit_rad(angle);
  double phase_error = tools::limit_rad(measured_phase - phase_);
  phase_ = tools::limit_rad(phase_ + kp_ * phase_error);

  // 2 帧后锁定
  if (!locked_ && dt > 0) locked_ = true;

  // --- 计算开火窗口 ---
  dec.phase = phase_;

  // 当前相位对应的装甲板
  dec.best_armor_id = armor_id_from_phase(phase_);

  // 装甲板法线与云台-目标连线的夹角
  // 当夹角 < window_half_angle_ 时，认为装甲板正对云台
  double armor_angle = phase_ + dec.best_armor_id * 2.0 * M_PI / armor_num_;
  double angle_to_gimbal = tools::limit_rad(armor_angle - M_PI);  // 装甲板法线指向云台
  dec.can_fire = std::abs(angle_to_gimbal) < window_half_angle_;

  // 下次窗口时间
  double armor_step = 2.0 * M_PI / armor_num_;  // 每块装甲板角度间隔
  double time_to_next = (armor_step / 2.0 - std::abs(angle_to_gimbal)) / std::abs(omega);
  dec.next_window_t = std::max(0.0, time_to_next);

  prev_omega_ = omega;
  return dec;
}

void AntiSpinner::reset()
{
  phase_ = 0.0;
  prev_omega_ = 0.0;
  locked_ = false;
}

int AntiSpinner::armor_id_from_phase(double phase) const
{
  // 将相位映射到最近的装甲板
  double step = 2.0 * M_PI / armor_num_;
  int id = static_cast<int>(std::round(phase / step)) % armor_num_;
  if (id < 0) id += armor_num_;
  return id;
}

}  // namespace auto_aim
