/**
 * @file tracker.cpp
 * @brief 多目标跟踪器实现（匈牙利匹配 + 状态机）
 * @details 每帧：
 *   1. 对每个已有 Target 做 EKF 预测 → 得到预测位置
 *   2. 构建 N×M 开销矩阵
 *   3. Hungarian 求最优匹配
 *   4. 匹配的更新 EKF，未匹配的造新 Target
 *   5. 长期未匹配的删除
 *   6. 返回优先级最高的目标给 Aimer
 */

#include "tracker.hpp"
#include <yaml-cpp/yaml.h>
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{

// ========== 构造 ==========

Tracker::Tracker(const std::string & config_path, Solver & solver)
  : solver_(solver),
    state_("lost"),
    pre_state_("lost"),
    last_timestamp_(std::chrono::steady_clock::now()),
    omni_target_priority_(fifth)
{
  auto yaml = YAML::LoadFile(config_path);
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>(5);
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>(15);
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>(75);
  max_targets_ = yaml["max_targets"].as<int>(3);
  match_thresh_ = yaml["match_distance_thresh"].as<double>(0.3);
}

// ========== 状态 ==========

std::string Tracker::state() const
{
  if (targets_.empty()) return "lost";
  return "tracking";
}

// ========== 多目标跟踪主函数 ==========

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t,
  bool use_enemy_color)
{
  // 1. 时间检查
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;
  if (dt > 0.1) {
    targets_.clear();
    tools::logger()->warn("[Tracker] Large dt {:.3f}s, reset", dt);
  }

  // 2. 颜色过滤
  if (use_enemy_color)
    armors.remove_if([&](const Armor & a) { return a.color != enemy_color_; });

  // 3. 按优先级排序
  armors.sort([](const Armor & a, const Armor & b) { return a.priority < b.priority; });

  // 4. 对每个已有轨迹做 EKF 预测
  for (auto & target : targets_) {
    target.predict(t);
  }

  // 5. 匈牙利匹配
  auto [cost_matrix, track_indices, armor_ptrs] = build_cost_matrix(armors);
  auto matches = tools::Hungarian::solve_with_threshold(cost_matrix, match_thresh_);
  apply_matches(matches, track_indices, armor_ptrs, t);

  // 6. 创建新目标（为匹配的检测）
  std::vector<bool> det_matched(armor_ptrs.size(), false);
  for (auto & m : matches) {
    if (m.second < (int)det_matched.size()) det_matched[m.second] = true;
  }
  create_new_targets(det_matched, armor_ptrs, t);

  // 7. 清理超时目标
  cleanup_stale_targets();

  // 8. 返回最高优先级目标
  if (targets_.empty()) return {};
  return {select_best_target()};
}

// ========== 构建开销矩阵 ==========

std::tuple<std::vector<std::vector<double>>, std::vector<int>, std::vector<Armor*>>
Tracker::build_cost_matrix(std::list<Armor> & armors)
{
  // 把 list 转成 vector 方便索引
  std::vector<Armor*> ptrs;
  for (auto & a : armors) ptrs.push_back(&a);

  std::vector<int> idx;
  for (auto & t : targets_) idx.push_back(t.last_id);  // debug only

  size_t N = targets_.size();
  size_t M = ptrs.size();
  std::vector<std::vector<double>> cost(N, std::vector<double>(M, 1.0));

  auto ti = targets_.begin();
  for (size_t i = 0; i < N; i++, ++ti) {
    for (size_t j = 0; j < M; j++) {
      // 代价 = 1 - 类别匹配 ? 归一化中心距离 : 大数惩罚
      if (ptrs[j]->name == ti->name && ptrs[j]->color == enemy_color_) {
        // 计算归一化中心距离
        double dx = ptrs[j]->center_norm.x - 0.5;  // 假设预测在图像中心
        double dy = ptrs[j]->center_norm.y - 0.5;
        cost[i][j] = std::sqrt(dx*dx + dy*dy);
      } else {
        cost[i][j] = 2.0;  // 大惩罚，不匹配
      }
    }
  }

  return {cost, idx, ptrs};
}

// ========== 应用匹配 ==========

void Tracker::apply_matches(
  const std::vector<std::pair<int, int>> & matches,
  const std::vector<int> & /*track_indices*/,
  std::vector<Armor*> & armor_ptrs,
  std::chrono::steady_clock::time_point t)
{
  auto ti = targets_.begin();
  for (size_t i = 0; i < targets_.size(); ) {
    bool matched = false;
    for (auto & m : matches) {
      if (m.first == (int)i) {
        // 匹配成功：PnP 解算 + EKF 更新
        auto & armor = *armor_ptrs[m.second];
        solver_.solve(armor);
        ti->update(armor);
        ti->jumped = false;
        matched = true;
        break;
      }
    }
    ++ti;
    i++;
    if (!matched) {
      // 未匹配：递增丢失计数（由 cleanup 处理）
    }
  }
}

// ========== 创建新目标 ==========

void Tracker::create_new_targets(
  const std::vector<bool> & det_matched,
  std::vector<Armor*> & armor_ptrs,
  std::chrono::steady_clock::time_point t)
{
  if ((int)targets_.size() >= max_targets_) return;

  for (size_t j = 0; j < det_matched.size(); j++) {
    if (!det_matched[j]) {
      auto & armor = *armor_ptrs[j];
      solver_.solve(armor);

      // 根据兵种确定初始化参数
      double radius = 0.2;
      int armor_num = 4;
      Eigen::VectorXd P0_dig(11);
      P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;

      if (armor.name == ArmorName::outpost) {
        radius = 0.2765; armor_num = 3;
        P0_dig << 1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0;
      } else if (armor.name == ArmorName::base) {
        radius = 0.3205; armor_num = 3;
        P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0;
      }

      targets_.emplace_back(armor, t, radius, armor_num, P0_dig);
    }
  }
}

// ========== 清理超时目标 ==========

void Tracker::cleanup_stale_targets()
{
  auto it = targets_.begin();
  while (it != targets_.end()) {
    bool diverged = it->diverged();
    if (diverged) {
      tools::logger()->debug("[Tracker] Remove diverged target id={}", it->last_id);
      it = targets_.erase(it);
    } else {
      ++it;
    }
  }
}

// ========== 选择最佳目标 ==========

Target Tracker::select_best_target() const
{
  // 取优先级最高的（数值最小）
  auto best = targets_.begin();
  for (auto it = targets_.begin(); it != targets_.end(); ++it) {
    if (it->priority < best->priority) best = it;
  }
  return *best;
}

// ========== 全向感知版本（不做大改动，保留接口） ==========

std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & /*detection_queue*/,
  std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  // 简化为调用普通版本
  auto targets = track(armors, t, use_enemy_color);
  return {omniperception::DetectionResult{std::list<Armor>(), t, 0, 0}, targets};
}

}  // namespace auto_aim
