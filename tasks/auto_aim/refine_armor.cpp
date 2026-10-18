/**
 * @file refine_armor.cpp
 * @brief 装甲板角点修正实现
 * @details 基于灯条检测的局部角点精修算法。
 *          从完整 Detector 中提取的核心修正逻辑，删去了全图检测/配对/NMS 等无关部分。
 */

#include "refine_armor.hpp"

#include <limits>

#include "tools/img_tools.hpp"

namespace auto_aim
{

// =========================== 局部辅助函数 ===========================

/**
 * @brief 灯条几何合法性检查
 * @param[in] angle_error 灯条与竖直方向的夹角误差（弧度）
 * @param[in] ratio 灯条长宽比
 * @param[in] length 灯条长度（像素）
 * @return true=该灯条符合几何约束，false=不符合（太短/太偏/太方）
 *
 * 检查三项指标：
 * - 角度误差 < 45°（灯条应接近垂直，因为装甲板是竖直安装在车身上的）
 * - 长宽比 1.5~20（灯条是细长条，不是方块也不是细丝）
 * - 长度 > 8px（太小的很可能是远处噪点或极小目标）
 */
static bool is_lightbar_valid(double angle_error, double ratio, double length)
{
  constexpr double MAX_ANGLE_ERROR = 45.0 * CV_PI / 180.0;  // 45° → 弧度
  constexpr double MIN_RATIO = 1.5;
  constexpr double MAX_RATIO = 20.0;
  constexpr double MIN_LENGTH = 8.0;  // 像素

  return angle_error < MAX_ANGLE_ERROR
      && ratio > MIN_RATIO && ratio < MAX_RATIO
      && length > MIN_LENGTH;
}

/**
 * @brief 从轮廓中提取颜色信息
 * @param[in] bgr_img  原始 BGR 图像
 * @param[in] contour  轮廓点集
 * @return 检测到的颜色（red/blue/extinguish/purple）
 *
 * 颜色判断方法：
 * 1. 创建轮廓的 mask
 * 2. 取 mask 区域的 BGR 均值
 * 3. 比较 B（蓝色通道）和 R（红色通道）的强度：
 *    - B > R*1.5 → 蓝色
 *    - R > B*1.5 → 红色
 *    - 其他 → 熄灭状态
 *
 * @note 这是简化版判断，完整版的 Detector 有更精确的 HSV 方法。
 *       但对于角点修正这个目的，BGR 比值已经足够。
 */
// =========================== 主修正函数 ===========================

bool refine_armor_corners(Armor & armor, const cv::Mat & bgr_img, double threshold)
{
  /**
   * ## 算法详解
   *
   * ### 为什么 YOLO 角点需要修正？
   * YOLO 输出的角点是基于关键点回归得到的，受限于训练数据和模型容量，
   * 角点位置通常有几个像素的误差。而灯条的 minAreaRect 直接基于图像轮廓，
   * 在灯条清晰的场景下（高对比度），角点精度可达亚像素级。
   *
   * ### 修正流程
   * 1. 从 YOLO 的 4 角点估算灯条方向，沿该方向扩展搜索区域
   * 2. 在扩展后的 ROI 内做二值化（使用主 config 中的 threshold 参数）
   * 3. 提取轮廓 → minAreaRect → 候选灯条
   * 4. 找到离原始角点最近的左/右灯条
   * 5. 用灯条的 top/bottom 更新 armor 的四个角点
   *
   * ### 什么情况下修正会失败？
   * - 装甲板太靠近图像边缘（ROI 出界）
   * - 灯条对比度极低（二值化后提取不到轮廓）
   * - YOLO 角点偏差过大（>15px，说明检测本身就有问题）
   */

  // ===== 步骤 1：计算搜索 ROI =====
  // 从 YOLO 的四个角点估算灯条的方向和位置
  auto tl = armor.points[0];  // 左上
  auto tr = armor.points[1];  // 右上
  auto br = armor.points[2];  // 右下
  auto bl = armor.points[3];  // 左下

  // 计算左右灯条的方向向量（从上到下）
  auto lt2b = bl - tl;        // 左灯条方向：从左上指向左下
  auto rt2b = br - tr;        // 右灯条方向：从右上指向右下

  // 沿灯条方向将搜索区域延伸一倍（确保能包住整个灯条轮廓）
  auto tl1 = (tl + bl) / 2 - lt2b;
  auto bl1 = (tl + bl) / 2 + lt2b;
  auto br1 = (tr + br) / 2 + rt2b;
  auto tr1 = (tr + br) / 2 - rt2b;

  // 计算左右方向向量，然后缩放到 75% 宽度
  // 75% 是为了排除灯条外侧的背景干扰
  auto tl2tr = tr1 - tl1;
  auto bl2br = br1 - bl1;

  auto tl2 = (tl1 + tr) / 2 - 0.75 * tl2tr;
  auto tr2 = (tl1 + tr) / 2 + 0.75 * tl2tr;
  auto bl2 = (bl1 + br) / 2 - 0.75 * bl2br;
  auto br2 = (bl1 + br) / 2 + 0.75 * bl2br;

  // 构造最小外接矩形作为最终 ROI
  std::vector<cv::Point> points = {tl2, tr2, br2, bl2};
  auto armor_rotaterect = cv::minAreaRect(points);
  cv::Rect boundingBox = armor_rotaterect.boundingRect();

  // ===== 步骤 2：边界检查 =====
  // ROI 不能超出图像边界，否则 cv::Mat 切片会失败
  if (boundingBox.x < 0 || boundingBox.y < 0 ||
      boundingBox.x + boundingBox.width > bgr_img.cols ||
      boundingBox.y + boundingBox.height > bgr_img.rows) {
    return false;
  }

  // 从原图中裁剪 ROI
  cv::Mat armor_roi = bgr_img(boundingBox);
  if (armor_roi.empty()) {
    return false;
  }

  // ===== 步骤 3：在 ROI 内提取灯条 =====
  cv::Mat gray_img;
  cv::cvtColor(armor_roi, gray_img, cv::COLOR_BGR2GRAY);

  cv::Mat binary_img;
  cv::threshold(gray_img, binary_img, threshold, 255, cv::THRESH_BINARY);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

  // 收集所有合法的候选灯条
  struct CandidateLightbar
  {
    cv::Point2f top, bottom;
  };
  std::vector<CandidateLightbar> candidates;

  for (const auto & contour : contours) {
    auto rotated_rect = cv::minAreaRect(contour);

    // 从旋转矩形提取灯条端点（长轴两端）
    cv::Point2f vertices[4];
    rotated_rect.points(vertices);

    // 灯条中心到端点的向量（沿长轴方向）
    cv::Point2f rect_center = rotated_rect.center;
    cv::Size2f rect_size = rotated_rect.size;

    // 长轴方向的两个端点 = top 和 bottom
    float angle_rad = rotated_rect.angle * CV_PI / 180.0;
    float half_long = std::max(rect_size.width, rect_size.height) / 2.0f;
    float dir_x = std::sin(angle_rad);
    float dir_y = -std::cos(angle_rad);

    cv::Point2f top = rect_center + cv::Point2f(dir_x * half_long, dir_y * half_long);
    cv::Point2f bottom = rect_center - cv::Point2f(dir_x * half_long, dir_y * half_long);

    // 如果 bottom 的 y 坐标比 top 小（方向反了），交换
    if (bottom.y < top.y) {
      std::swap(top, bottom);
    }

    // 计算灯条几何属性并筛选
    double length = std::max(rect_size.width, rect_size.height);
    double width = std::min(rect_size.width, rect_size.height);
    double ratio = (width > 0) ? length / width : 0;
    double angle_error = std::abs(angle_rad);  // 灯条与水平轴的夹角

    // 角度误差需要转成"与竖直方向的偏差"
    // 竖直方向 = -90° 或 90°，所以 angle_error 取与 90° 的偏差
    double angle_from_vertical = std::abs(angle_rad - CV_PI / 2.0);
    angle_from_vertical = std::min(angle_from_vertical, std::abs(angle_rad + CV_PI / 2.0));

    if (is_lightbar_valid(angle_from_vertical, ratio, length)) {
      candidates.push_back({top, bottom});
    }
  }

  if (candidates.size() < 2) return false;

  // ===== 步骤 4：灯条匹配 =====
  // 将候选灯条分别匹配到 YOLO 的左右两侧
  // 左灯条：距离 tl（左上）和 bl（左下）最近的
  // 右灯条：距离 tr（右上）和 br（右下）最近的
  CandidateLightbar * closest_left = nullptr;
  CandidateLightbar * closest_right = nullptr;
  float min_dist_left = std::numeric_limits<float>::max();
  float min_dist_right = std::numeric_limits<float>::max();

  // ROI 坐标系 → 原图坐标系的偏移量
  cv::Point2f roi_offset(boundingBox.x, boundingBox.y);

  for (auto & cand : candidates) {
    // 左灯条匹配距离 = cand.top 到 tl 的距离 + cand.bottom 到 bl 的距离
    float d_left = cv::norm(tl - (cand.top + roi_offset))
                 + cv::norm(bl - (cand.bottom + roi_offset));
    if (d_left < min_dist_left) {
      min_dist_left = d_left;
      closest_left = &cand;
    }

    // 右灯条匹配距离 = cand.bottom 到 br 的距离 + cand.top 到 tr 的距离
    // 注意：右灯条的 top 应与 tr（右上）匹配，bottom 应与 br（右下）匹配
    float d_right = cv::norm(br - (cand.bottom + roi_offset))
                  + cv::norm(tr - (cand.top + roi_offset));
    if (d_right < min_dist_right) {
      min_dist_right = d_right;
      closest_right = &cand;
    }
  }

  // ===== 步骤 5：应用修正 =====
  // 只有总匹配距离 < 15 像素时才接受修正
  // 15 像素是一个经验值，大约对应 640p 图像中装甲板宽度的 10%
  if (closest_left && closest_right && (min_dist_left + min_dist_right) < 15.0f) {
    armor.points[0] = closest_left->top + roi_offset;     // 新左上
    armor.points[1] = closest_right->top + roi_offset;    // 新右上
    armor.points[2] = closest_right->bottom + roi_offset;  // 新右下
    armor.points[3] = closest_left->bottom + roi_offset;   // 新左下
    return true;
  }

  return false;
}

}  // namespace auto_aim
