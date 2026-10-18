#ifndef AUTO_AIM__YOLO_TRT_HPP
#define AUTO_AIM__YOLO_TRT_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <memory>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/refine_armor.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

/**
 * @brief TensorRT YOLO11-Pose 推理后端。
 *
 * 加载由 YOLO11-Pose ONNX 构建的 TensorRT engine（.engine）。
 * 输入固定 [1,3,640,640]，输出 [1,25,8400]
 * （4 bbox + 9 类分数 + 4 关键点×(x,y,vis)）。
 * 支持 FP16 量化（INT8 需 PTQ 校准）。必须在具备 CUDA 的机器上运行，
 * engine 与 GPU 架构绑定，须在目标机（Jetson Orin NX）本机构建。
 *
 * Usage:
 *   1. 在 Jetson 本机将 ONNX 构建为 engine：
 *      trtexec --onnx=assets/armor_pose_best.onnx --saveEngine=assets/armor_pose_best.engine --fp16
 *   2. 配置 yolo_name: "yolo11_trt"
 *   3. 配置 yolo_trt_engine_path: "assets/armor_pose_best.engine"
 */
class YOLO_TRT : public YOLOBase
{
public:
  YOLO_TRT(const std::string & config_path, bool debug);
  ~YOLO_TRT() override;

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  // --- Config ---
  std::string engine_path_, device_;
  std::string save_path_;
  bool debug_, use_roi_, use_traditional_;
  double min_confidence_, binary_threshold_;
  double color_filter_thresh_ = 1.5;   ///< 灯条颜色判定阈值（B>R*thresh→蓝，R>B*thresh→红），越小越严格

  const int input_h_ = 640;
  const int input_w_ = 640;
  const int class_num_ = 9;        // YOLO11-Pose 9 类 (one~five/sentry/outpost/base/not_armor)
  const float nms_threshold_ = 0.3f;
  double score_threshold_;   ///< 检测初筛 / NMS 阈值，构造时取自 min_confidence_

  cv::Rect roi_;
  cv::Point2f offset_;
  cv::Mat tmp_img_;

  // --- TensorRT internals (opaque pointer to hide nvinfer1 headers) ---
  struct TRTContext;
  std::unique_ptr<TRTContext> ctx_;

  // --- Pre/Post processing ---
  void preprocess(const cv::Mat & bgr_img, float * gpu_input);
  std::list<Armor> parse(
    double scale, float * cpu_output, const cv::Mat & bgr_img, int frame_count);

  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;
  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  void save(const Armor & armor) const;
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO_TRT_HPP
