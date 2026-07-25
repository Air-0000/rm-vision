/**
 * @file voter.hpp
 * @brief 装甲板统计投票器
 * @details 用于统计各类装甲板（颜色 × 编号 × 类型）出现的频次，
 *          可用于多帧投票确认，提高检测鲁棒性。
 *
 * 管线位置：跟踪模块内部使用，辅助装甲板 ID 确认和切换判断。
 * 实现：通过一维数组展开三维枚举空间（COLORS × ARMOR_NAMES × ARMOR_TYPES），
 *       vote() 增加计数，count() 读取当前计数。
 */

#ifndef AUTO_AIM__VOTER_HPP
#define AUTO_AIM__VOTER_HPP

#include <vector>

#include "armor.hpp"

namespace auto_aim
{

/**
 * @brief 装甲板统计投票器
 * @details 对装甲板检测结果按 (颜色, 编号, 类型) 三个维度进行累积计数，
 *          用于多帧一致性判断。每次新一帧检测到装甲板时调用 vote()，
 *          查询某类装甲板的出现频次时调用 count()。
 */
class Voter
{
public:
  Voter();

  /**
   * @brief 为指定装甲板投一票
   * @param[in] color  装甲板颜色（Color::BLUE / Color::RED）
   * @param[in] name   装甲板编号（B1..B5, BO, BS, R1..R5, RO, RS）
   * @param[in] type   装甲板类型（ArmorType::SMALL / LARGE）
   */
  void vote(const Color color, const ArmorName name, const ArmorType type);

  /**
   * @brief 查询指定装甲板的累计得票数
   * @param[in] color  颜色
   * @param[in] name   编号
   * @param[in] type   类型
   * @return 累计计数
   */
  std::size_t count(const Color color, const ArmorName name, const ArmorType type);

private:
  std::vector<std::size_t> count_;  ///< 展平后的计数数组

  /**
   * @brief 将三维枚举映射到一维数组下标
   * @param[in] color  颜色
   * @param[in] name   编号
   * @param[in] type   类型
   * @return 一维数组中的索引位置
   * @note 索引公式: color * N_name * N_type + name * N_type + type
   */
  std::size_t index(const Color color, const ArmorName name, const ArmorType type) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__VOTER_HPP
