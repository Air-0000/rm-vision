/**
 * @file yolo.cpp
 * @brief YOLO 工厂类实现
 * @details 根据配置文件中的 yolo_name 字段，实例化对应的 YOLO 子类。
 *
 * 当前支持的 yolo_name 值（全部走 TensorRT 后端，加载 .engine 文件）：
 * - "yolov5_trt"  → TensorRT 后端，兼容 yolov5 引擎
 * - "yolo11_trt"  → TensorRT 后端，兼容 yolo11 引擎
 * - "yolov5" / "yolo8" / "yolo11" → 兼容旧配置，自动映射到 TensorRT 后端
 *
 * @note TensorRT 是唯一支持的推理后端。
 *       OpenCV DNN / ONNX Runtime / OpenVINO 等后端已移除。
 */

#include "yolo.hpp"

#include <yaml-cpp/yaml.h>

#ifdef USE_TENSORRT
#include "yolos/yolo_trt.hpp"
#endif

namespace auto_aim
{
YOLO::YOLO(const std::string & config_path, bool debug)
{
#ifdef USE_TENSORRT
  auto yaml = YAML::LoadFile(config_path);
  auto yolo_name = yaml["yolo_name"].as<std::string>();

  // 所有 yolo_name 值统一映射到 YOLO_TRT（TensorRT 后端）
  yolo_ = std::make_unique<YOLO_TRT>(config_path, debug);
#else
  (void)config_path;
  (void)debug;
#endif
}

std::list<Armor> YOLO::detect(const cv::Mat & img, int frame_count)
{
  if (yolo_) {
    return yolo_->detect(img, frame_count);
  }
  return {};
}

std::list<Armor> YOLO::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  if (yolo_) {
    return yolo_->postprocess(scale, output, bgr_img, frame_count);
  }
  return {};
}

}  // namespace auto_aim
