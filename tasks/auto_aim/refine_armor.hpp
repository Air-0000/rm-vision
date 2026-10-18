/**
 * @file refine_armor.hpp
 * @brief 装甲板角点修正（基于灯条检测的二次精修）
 * @details YOLO 输出的角点通常是够用的，但偶尔会有几个像素的偏移。
 *          本模块在 YOLO 检测框附近做局部的传统灯条检测，
 *          用 minAreaRect 得到的灯条角点替换 YOLO 的角点，提升 PnP 精度。
 *
 *          相比完整版 Detector（detector.hpp），本模块：
 *          - 只做单装甲板修正，不做全图检测
 *          - 不依赖 Classifier（数字分类已在 YOLO 阶段完成）
 *          - 不依赖灯条配对/NMS 等完整管线
 *
 * 调用位置：YOLO_TRT::detect() 后处理阶段，对每个检测框调用一次
 */

#ifndef AUTO_AIM__REFINE_ARMOR_HPP
#define AUTO_AIM__REFINE_ARMOR_HPP

#include <opencv2/opencv.hpp>
#include "armor.hpp"

namespace auto_aim
{

/**
 * @brief 对 YOLO 检测到的单个装甲板做角点修正
 * @param[in/out] armor  装甲板（输入 YOLO 原始角点，输出修正后的角点）
 * @param[in]     bgr_img 原始 BGR 图像
 * @param[in]     threshold 二值化阈值 [0,255]（从 config 读取的 threshold 参数）
 * @return true=修正成功, false=修正失败（保持原始角点不变）
 *
 * @details
 * 算法流程：
 * 1. 根据 YOLO 给出的 4 角点，沿灯条方向扩展得到搜索 ROI
 * 2. 在 ROI 内做二值化 + findContours + minAreaRect 提取灯条
 * 3. 找到距原始角点最近的左右灯条
 * 4. 用找到的灯条 top/bottom 替换 armor.points[0..3]
 *
 * @note 修正失败时不改变 armor.points，调用方应使用原始的 YOLO 角点。
 *       失败场景：ROI 超出图像边界、ROI 内找不到至少 2 个灯条、匹配距离 > 15px
 */
bool refine_armor_corners(
  Armor & armor, const cv::Mat & bgr_img, double threshold);

}  // namespace auto_aim

#endif  // AUTO_AIM__REFINE_ARMOR_HPP
