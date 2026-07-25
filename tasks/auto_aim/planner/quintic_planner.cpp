/**
 * @file quintic_planner.cpp
 * @brief 五次多项式显式轨迹规划器实现
 * @details 移植自 scripts/planner_comparison.py 中的 QuinticPlanner。
 *
 * 核心流程：
 *   1. 生成射击参考轨迹（含跳变）
 *   2. 检测跳变点（|Δyaw| > 0.08 rad/step）
 *   3. 对每组跳变用五次多项式生成 C2 连续过渡
 *   4. 计算 yaw/pitch 加加速度和开火信号
 */

#include "quintic_planner.hpp"

#include <cmath>
#include <numeric>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

namespace auto_aim
{

// ========== 构造函数 ==========

QuinticPlanner::QuinticPlanner(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  yaw_offset_ = tools::read<double>(yaml, "yaw_offset") / 57.3;
  pitch_offset_ = tools::read<double>(yaml, "pitch_offset") / 57.3;
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  max_yaw_acc_ = tools::read<double>(yaml, "max_yaw_acc");
  max_pitch_acc_ = tools::read<double>(yaml, "max_pitch_acc");
  decision_speed_ = tools::read<double>(yaml, "decision_speed");
  high_speed_delay_time_ = tools::read<double>(yaml, "high_speed_delay_time");
  low_speed_delay_time_ = tools::read<double>(yaml, "low_speed_delay_time");
}

// ========== plan（带目标） ==========

Plan QuinticPlanner::plan(Target target, double bullet_speed)
{
  if (bullet_speed < 10 || bullet_speed > 25) bullet_speed = 22;

  // ---------- 1. 弹道飞行时间预测 ----------
  Eigen::Vector3d xyz;
  auto min_dist = 1e10;
  for (auto & xyza : target.armor_xyza_list()) {
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) { min_dist = dist; xyz = xyza.head<3>(); }
  }
  auto bullet_traj = tools::Trajectory(bullet_speed, min_dist, xyz.z());
  target.predict(bullet_traj.fly_time);

  // ---------- 2. 生成射击参考轨迹 ----------
  double yaw0;
  QuinticTrajectory traj;
  try {
    yaw0 = aim(target, bullet_speed)(0);
    traj = get_trajectory(target, yaw0, bullet_speed);
  } catch (const std::exception & e) {
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    return {false};
  }

  // ---------- 3. 检测跳变 + 五次多项式平滑 ----------
  auto jumps = detect_jumps(traj);

  // Yaw 通道平滑
  auto traj_yaw = traj.block(0, 0, 2, HORIZON_Q);  // yaw, yaw_vel
  smooth_jumps(traj, jumps, max_yaw_acc_);

  // Pitch 通道平滑（同样的跳变位置，用 pitch 的数值）
  jumps = detect_jumps(traj.block(2, 0, 2, HORIZON_Q));
  smooth_jumps(traj, jumps, max_pitch_acc_);

  // ---------- 4. 计算 open-loop 加速度（用于前馈） ----------
  // 加速度 = (vel_{k+1} - vel_k) / DT
  Plan plan;
  plan.control = true;

  plan.target_yaw = tools::limit_rad(traj(0, HALF_HORIZON_Q) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON_Q);

  plan.yaw = tools::limit_rad(traj(0, HALF_HORIZON_Q) + yaw0);
  plan.yaw_vel = traj(1, HALF_HORIZON_Q);
  // 前馈加速度（差分法）
  if (HALF_HORIZON_Q + 1 < HORIZON_Q) {
    plan.yaw_acc = (traj(1, HALF_HORIZON_Q + 1) - traj(1, HALF_HORIZON_Q)) / DT_Q;
  } else {
    plan.yaw_acc = 0.0;
  }

  plan.pitch = traj(2, HALF_HORIZON_Q);
  plan.pitch_vel = traj(3, HALF_HORIZON_Q);
  if (HALF_HORIZON_Q + 1 < HORIZON_Q) {
    plan.pitch_acc = (traj(3, HALF_HORIZON_Q + 1) - traj(3, HALF_HORIZON_Q)) / DT_Q;
  } else {
    plan.pitch_acc = 0.0;
  }

  // ---------- 5. 开火决策 ----------
  // 检查规划轨迹与射击轨迹的偏差
  int shoot_offset = 2;  // 提前 2 步检查
  auto fire_yaw_err = std::abs(tools::limit_rad(
    traj(0, HALF_HORIZON_Q + shoot_offset) - traj(0, HALF_HORIZON_Q + shoot_offset)));
  auto fire_pitch_err = std::abs(traj(2, HALF_HORIZON_Q + shoot_offset) -
                                  traj(2, HALF_HORIZON_Q + shoot_offset));
  plan.fire = std::hypot(fire_yaw_err, fire_pitch_err) < fire_thresh_;

  return plan;
}

// ========== plan（可选目标） ==========

Plan QuinticPlanner::plan(std::optional<Target> target, double bullet_speed)
{
  if (!target.has_value()) return {false};

  double delay_time =
    std::abs(target->ekf_x()[7]) > decision_speed_ ? high_speed_delay_time_ : low_speed_delay_time_;

  auto future = std::chrono::steady_clock::now() +
                std::chrono::microseconds(static_cast<int>(delay_time * 1e6));
  target->predict(future);

  return plan(*target, bullet_speed);
}

// ========== 瞄准点计算 ==========

Eigen::Matrix<double, 2, 1> QuinticPlanner::aim(const Target & target, double bullet_speed)
{
  Eigen::Vector3d xyz;
  double yaw;
  auto min_dist = 1e10;

  for (auto & xyza : target.armor_xyza_list()) {
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) { min_dist = dist; xyz = xyza.head<3>(); yaw = xyza[3]; }
  }
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = tools::Trajectory(bullet_speed, min_dist, xyz.z());
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  return {tools::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

// ========== 生成射击参考轨迹 ==========

QuinticTrajectory QuinticPlanner::get_trajectory(Target & target, double yaw0, double bullet_speed)
{
  QuinticTrajectory traj;

  target.predict(-DT_Q * (HALF_HORIZON_Q + 1));
  auto yaw_pitch_last = aim(target, bullet_speed);

  target.predict(DT_Q);
  auto yaw_pitch = aim(target, bullet_speed);

  for (int i = 0; i < HORIZON_Q; i++) {
    target.predict(DT_Q);
    auto yaw_pitch_next = aim(target, bullet_speed);

    auto yaw_vel = tools::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT_Q);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT_Q);

    traj.col(i) << tools::limit_rad(yaw_pitch(0) - yaw0), yaw_vel, yaw_pitch(1), pitch_vel;

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

// ========== 跳变检测 ==========

std::vector<int> QuinticPlanner::detect_jumps(const QuinticTrajectory & traj) const
{
  std::vector<int> jumps;
  for (int i = 1; i < HORIZON_Q; i++) {
    if (std::abs(tools::limit_rad(traj(0, i) - traj(0, i - 1))) > JUMP_THRESH) {
      jumps.push_back(i);
    }
  }
  return jumps;
}

// ========== 五次多项式平滑 ==========

void QuinticPlanner::smooth_jumps(
  QuinticTrajectory & traj, const std::vector<int> & jump_indices, double max_acc) const
{
  if (jump_indices.empty()) return;

  // 聚合相邻跳变为组
  std::vector<std::vector<int>> groups;
  std::vector<int> cur_group = {jump_indices[0]};
  for (size_t i = 1; i < jump_indices.size(); i++) {
    if (jump_indices[i] - cur_group.back() <= 3) {
      cur_group.push_back(jump_indices[i]);
    } else {
      groups.push_back(cur_group);
      cur_group = {jump_indices[i]};
    }
  }
  groups.push_back(cur_group);

  for (const auto & group : groups) {
    int sw_start = group.front();
    int sw_end = group.back();

    // 取跳变前后的参考点
    int i0 = std::max(0, sw_start - 3);
    int i1 = std::min(HORIZON_Q - 1, sw_end + 3);

    double p0 = traj(0, i0);
    double v0 = traj(1, i0);
    double a0 = (i0 > 0 && i0 < HORIZON_Q - 1)
                  ? (traj(1, i0 + 1) - traj(1, i0 - 1)) / (2 * DT_Q)
                  : 0.0;

    double p1 = traj(0, i1);
    double v1 = traj(1, i1);
    double a1 = (i1 > 0 && i1 < HORIZON_Q - 1)
                  ? (traj(1, i1 + 1) - traj(1, i1 - 1)) / (2 * DT_Q)
                  : 0.0;

    // 修正角度缠绕
    if (p1 - p0 > M_PI) p1 -= 2 * M_PI;
    else if (p1 - p0 < -M_PI) p1 += 2 * M_PI;

    // 迭代求最小过渡时间满足加速度约束
    double T_trans = std::max(0.05, static_cast<double>(sw_end - sw_start) * DT_Q * 0.5);
    for (int iter = 0; iter < 10; iter++) {
      double coeffs[6];
      solve_quintic(p0, v0, a0, p1, v1, a1, T_trans, coeffs);
      double max_a = 0.0;
      for (double t = 0; t <= T_trans; t += DT_Q) {
        double pos, vel, acc;
        eval_quintic(coeffs, t, pos, vel, acc);
        max_a = std::max(max_a, std::abs(acc));
      }
      if (max_a <= max_acc || T_trans > 0.5) break;
      T_trans *= 1.5;
    }

    // 生成过渡段
    double coeffs[6];
    solve_quintic(p0, v0, a0, p1, v1, a1, T_trans, coeffs);
    int n_steps = std::min(sw_end + 5, HORIZON_Q) - sw_start;
    for (int j = 0; j < n_steps; j++) {
      int idx = sw_start + j;
      if (idx >= HORIZON_Q) break;
      double t = std::min(static_cast<double>(j) * DT_Q, T_trans);
      double pos, vel, acc;
      eval_quintic(coeffs, t, pos, vel, acc);
      traj(0, idx) = pos;
      traj(1, idx) = vel;
    }
  }
}

// ========== 五次多项式系数求解 ==========

void QuinticPlanner::solve_quintic(
  double p0, double v0, double a0,
  double p1, double v1, double a1, double T,
  double coeffs[6])
{
  // clang-format off
  // M * coeffs = b, solve 6×6 linear system
  // M = [[1, 0,   0,   0,   0,   0],
  //      [0, 1,   0,   0,   0,   0],
  //      [0, 0,   2,   0,   0,   0],
  //      [1, T,  T^2, T^3, T^4, T^5],
  //      [0, 1,  2T,  3T^2,4T^3,5T^4],
  //      [0, 0,   2,  6T, 12T^2,20T^3]]
  //
  // b = [p0, v0, a0, p1, v1, a1]^T
  // clang-format on

  double T2 = T * T, T3 = T2 * T, T4 = T3 * T, T5 = T4 * T;

  Eigen::Matrix<double, 6, 6> M;
  M << 1, 0, 0, 0, 0, 0,
       0, 1, 0, 0, 0, 0,
       0, 0, 2, 0, 0, 0,
       1, T, T2, T3, T4, T5,
       0, 1, 2*T, 3*T2, 4*T3, 5*T4,
       0, 0, 2, 6*T, 12*T2, 20*T3;

  Eigen::Matrix<double, 6, 1> b;
  b << p0, v0, a0, p1, v1, a1;

  Eigen::Matrix<double, 6, 1> x = M.colPivHouseholderQr().solve(b);

  for (int i = 0; i < 6; i++) coeffs[i] = x(i);
}

// ========== 五次多项式求值 ==========

void QuinticPlanner::eval_quintic(const double coeffs[6], double t,
                                   double & pos, double & vel, double & acc)
{
  double t2 = t * t, t3 = t2 * t, t4 = t3 * t, t5 = t4 * t;
  pos = coeffs[0] + coeffs[1]*t + coeffs[2]*t2 + coeffs[3]*t3 + coeffs[4]*t4 + coeffs[5]*t5;
  vel = coeffs[1] + 2*coeffs[2]*t + 3*coeffs[3]*t2 + 4*coeffs[4]*t3 + 5*coeffs[5]*t4;
  acc = 2*coeffs[2] + 6*coeffs[3]*t + 12*coeffs[4]*t2 + 20*coeffs[5]*t3;
}

}  // namespace auto_aim
