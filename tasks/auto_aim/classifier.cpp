/**
 * @file classifier.cpp
 * @brief 装甲板数字图案分类器实现
 * @details 使用 OpenCV DNN 加载 ONNX 模型，
 *          对裁剪出的装甲板数字区域灰度图进行分类，识别数字编号。
 *
 *          模型文件：assets/tiny_resnet.onnx
 *          - 输入：1×1×32×32 灰度图（像素值 [0, 255]，送入网络前归一化到 [0, 1]）
 *          - 输出：1×9 的 logits（对应 9 类：one~five, sentry, outpost, base, not_armor）
 *          - 后处理：Softmax 归一化后取 argmax
 */

#include "classifier.hpp"

#include <yaml-cpp/yaml.h>

namespace auto_aim
{

// ========== 步骤 1-2：初始化分类器 ==========

Classifier::Classifier(const std::string & config_path)
{
  /**
   * 从配置文件中读取模型路径，加载到 OpenCV DNN 中。
   */
  auto yaml = YAML::LoadFile(config_path);
  auto model = yaml["classify_model"].as<std::string>();

  net_ = cv::dnn::readNetFromONNX(model);
}

// ========== 步骤 1-2a：OpenCV DNN 分类推理 ==========

void Classifier::classify(Armor & armor)
{
  /**
   * 预处理：
   * 1. 将 pattern 转为灰度图（因为颜色信息对数字识别无帮助，反而增加计算量）
   * 2. letterbox 缩放到 32×32（保持宽高比，不足部分补 0）
   * 3. 转为 blob：NCHW 格式 (1×1×32×32)，像素值归一化到 [0, 1]
   */
  if (armor.pattern.empty()) {
    armor.name = ArmorName::not_armor;
    return;
  }

  cv::Mat gray;
  cv::cvtColor(armor.pattern, gray, cv::COLOR_BGR2GRAY);

  auto input = cv::Mat(32, 32, CV_8UC1, cv::Scalar(0));
  auto x_scale = static_cast<double>(32) / gray.cols;
  auto y_scale = static_cast<double>(32) / gray.rows;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(gray.rows * scale);
  auto w = static_cast<int>(gray.cols * scale);

  // 如果缩放后尺寸为 0（图案太小），标记为无效装甲板
  if (h == 0 || w == 0) {
    armor.name = ArmorName::not_armor;
    return;
  }
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(gray, input(roi), {w, h});

  auto blob = cv::dnn::blobFromImage(input, 1.0 / 255.0, cv::Size(), cv::Scalar());

  // 前向推理
  net_.setInput(blob);
  cv::Mat outputs = net_.forward();

  // ---------- Softmax 归一化 ----------
  // 为数值稳定性，先减去最大值再取 exp
  float max = *std::max_element(outputs.begin<float>(), outputs.end<float>());
  cv::exp(outputs - max, outputs);
  float sum = cv::sum(outputs)[0];
  outputs /= sum;

  // 取最大概率类别
  double confidence;
  cv::Point label_point;
  cv::minMaxLoc(outputs.reshape(1, 1), nullptr, &confidence, nullptr, &label_point);
  int label_id = label_point.x;

  armor.confidence = confidence;
  armor.name = static_cast<ArmorName>(label_id);
}

}  // namespace auto_aim
