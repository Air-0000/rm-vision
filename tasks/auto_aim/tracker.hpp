/**
 * @file tracker.hpp
 * @brief 多目标跟踪器（匈牙利匹配 + 状态机）
 * @details 匈牙利算法 + 状态机管理多个 Target 的生命周期。
 *          支持同时跟踪最多 max_targets 个敌方机器人，
 *          每帧在已有轨迹和当前检测之间做最优分配匹配。
 *
 * 管线位置：步骤 3（跟踪）
 *
 * 数据关联流程：
 *   1. 构建 N×M 开销矩阵（N=轨迹数，M=检测数）
 *      开销 = 1 - IoU(predict_bbox, detect_bbox)
 *   2. Hungarian 算法求最优匹配
 *   3. 匹配成功 → Target::update() + 标记 confirmed
 *   4. 未匹配轨迹 → age++，超过 max_age 则删除
 *   5. 未匹配检测 → 创建新 Target
 *
 * @note 开销矩阵使用归一化中心距离 + 类别一致性惩罚，
 *       不依赖图像特征（ReID），适合单目相机场景。
 */

#ifndef AUTO_AIM__TRACKER_HPP
#define AUTO_AIM__TRACKER_HPP

#include <Eigen/Dense>
#include <chrono>
#include <list>
#include <string>
#include <vector>

#include "armor.hpp"
#include "solver.hpp"
#include "target.hpp"
#include "tools/hungarian.hpp"
#include "tools/thread_safe_queue.hpp"

namespace auto_aim
{

/**
 * @brief 多目标跟踪器
 * @details 维护一个 Target 列表，每帧做匈牙利匹配。
 *          每个 Target 独立管理自己的状态机。
 *
 * 配置参数（tracker.yaml）：
 *   min_detect_count: 5          # 目标确认所需帧数
 *   max_temp_lost_count: 15      # 最大丢失容忍帧数
 *   max_targets: 3               # 最多同时跟踪目标数
 *   match_distance_thresh: 0.3   # 匹配距离阈值（像素归一化）
 */
class Tracker
{
public:
  Tracker(const std::string & config_path, Solver & solver);

  /// 返回当前状态（取最高优先级目标的状态）
  std::string state() const;

  /**
   * @brief 多目标跟踪主函数
   * @param[in/out] armors 当前帧检测到的装甲板列表
   * @param[in] t 当前时间戳
   * @return 活跃的 Target 列表（按优先级排序）
   */
  std::list<Target> track(
    std::list<Armor> & armors, std::chrono::steady_clock::time_point t,
    bool use_enemy_color = true);

  /// 全向感知版本（哨兵用）
  std::tuple<omniperception::DetectionResult, std::list<Target>> track(
    const std::vector<omniperception::DetectionResult> & detection_queue,
    std::list<Armor> & armors,
    std::chrono::steady_clock::time_point t, bool use_enemy_color = true);

private:
  Solver & solver_;
  Color enemy_color_;

  // ---------- 配置 ----------
  int min_detect_count_;
  int max_temp_lost_count_;
  int outpost_max_temp_lost_count_;
  int max_targets_;
  double match_thresh_;

  // ---------- 运行状态 ----------
  std::list<Target> targets_;            ///< 所有被跟踪的目标
  int next_id_ = 0;                      ///< 下一个目标 ID
  std::chrono::steady_clock::time_point last_timestamp_;
  ArmorPriority omni_target_priority_;
  std::string state_, pre_state_;

  /**
   * @brief 构建匈牙利匹配开销矩阵
   * @param[in] armors 检测到的装甲板列表
   * @return (cost_matrix, track_ids, armor_ptrs)
   */
  std::tuple<std::vector<std::vector<double>>,
             std::vector<int>,
             std::vector<Armor*>>
  build_cost_matrix(std::list<Armor> & armors);

  /**
   * @brief 从匹配结果更新各 Target
   */
  void apply_matches(
    const std::vector<std::pair<int, int>> & matches,
    const std::vector<int> & track_indices,
    std::vector<Armor*> & armor_ptrs,
    std::chrono::steady_clock::time_point t);

  /**
   * @brief 创建新 Target（未匹配的检测）
   */
  void create_new_targets(
    const std::vector<bool> & det_matched,
    std::vector<Armor*> & armor_ptrs,
    std::chrono::steady_clock::time_point t);

  /**
   * @brief 清理超时未匹配的 Target
   */
  void cleanup_stale_targets();

  /**
   * @brief 选择最高优先级目标（给 aimer 用）
   */
  Target select_best_target() const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TRACKER_HPP
