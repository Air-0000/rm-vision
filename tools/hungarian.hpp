/**
 * @file hungarian.hpp
 * @brief 匈牙利算法（Kuhn-Munkres）求解最优分配问题
 * @details 用于多目标跟踪中的数据关联。
 *          给定 N 个已有轨迹和 M 个当前检测，
 *          Hungarian 算法找到开销最小的 N→M 匹配。
 *
 * 复杂度：O(N³) 标准实现（非贪心近似）
 * 使用范围：N, M ≤ 20（RM 场景足够）
 */

#ifndef TOOLS__HUNGARIAN_HPP
#define TOOLS__HUNGARIAN_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace tools
{

/**
 * @brief 匈牙利算法求解器
 *
 * 用法：
 *   std::vector<std::vector<float>> cost(N, std::vector<float>(M));
 *   // ... fill cost matrix ...
 *   auto matches = Hungarian::solve(cost);
 *   for (auto & [track_id, det_id] : matches) { ... }
 */
class Hungarian
{
public:
  /**
   * @brief 求解最优分配（标准 O(N³) Hungarian）
   * @param[in] cost N×M 开销矩阵（N=轨迹数，M=检测数）
   * @return 匹配对列表 (track_idx, detection_idx)
   */
  static std::vector<std::pair<int, int>> solve(
    const std::vector<std::vector<double>> & cost)
  {
    if (cost.empty() || cost[0].empty()) return {};

    int N = static_cast<int>(cost.size());
    int M = static_cast<int>(cost[0].size());

    // 扩展到方阵（取最大值 + 1）
    int K = std::max(N, M);
    double max_cost = 0.0;
    for (auto & row : cost)
      for (double c : row)
        max_cost = std::max(max_cost, c);
    double pad = max_cost + 1.0;

    // 构建方阵
    std::vector<std::vector<double>> a(K, std::vector<double>(K, pad));
    for (int i = 0; i < N; i++)
      for (int j = 0; j < M; j++)
        a[i][j] = cost[i][j];

    // Hungarian 算法（最大化版本：取负号转为最小化）
    // 此处实现求最小化的标准 Hungarian
    std::vector<double> u(K + 1, 0.0), v(K + 1, 0.0);
    std::vector<int> p(K + 1, 0), way(K + 1, 0);

    for (int i = 1; i <= K; i++) {
      p[0] = i;
      int j0 = 0;
      std::vector<double> minv(K + 1, 1e18);
      std::vector<char> used(K + 1, false);
      do {
        used[j0] = true;
        int i0 = p[j0];
        double delta = 1e18;
        int j1 = 0;
        for (int j = 1; j <= K; j++) {
          if (!used[j]) {
            double cur = a[i0 - 1][j - 1] - u[i0] - v[j];
            if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
            if (minv[j] < delta) { delta = minv[j]; j1 = j; }
          }
        }
        for (int j = 0; j <= K; j++) {
          if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
          else         { minv[j] -= delta; }
        }
        j0 = j1;
      } while (p[j0] != 0);

      // Augmenting
      do {
        int j1 = way[j0];
        p[j0] = p[j1];
        j0 = j1;
      } while (j0);
    }

    // 提取匹配结果（只保留有效范围 N×M 内的）
    std::vector<std::pair<int, int>> matches;
    std::vector<bool> row_used(N, false), col_used(M, false);

    for (int j = 1; j <= K; j++) {
      if (p[j] > 0) {
        int track_idx = p[j] - 1;
        int det_idx = j - 1;
        if (track_idx < N && det_idx < M && a[track_idx][det_idx] < pad) {
          matches.push_back({track_idx, det_idx});
          row_used[track_idx] = true;
          col_used[det_idx] = true;
        }
      }
    }

    // 添加未匹配行（新轨迹）和未匹配列（新目标）的占位
    // 调用方自行处理 unmatched_tracks / unmatched_detections

    return matches;
  }

  /**
   * @brief 带阈值的匹配：只返回开销低于阈值的匹配
   */
  static std::vector<std::pair<int, int>> solve_with_threshold(
    const std::vector<std::vector<double>> & cost, double threshold)
  {
    auto all = solve(cost);
    std::vector<std::pair<int, int>> filtered;
    for (auto & m : all) {
      if (m.first < (int)cost.size() && m.second < (int)cost[0].size()) {
        if (cost[m.first][m.second] <= threshold) {
          filtered.push_back(m);
        }
      }
    }
    return filtered;
  }
};

}  // namespace tools

#endif  // TOOLS__HUNGARIAN_HPP
