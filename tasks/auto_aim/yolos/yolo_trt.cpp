/**
 * @file yolo_trt.cpp
 * @brief TensorRT YOLO 推理后端实现
 * @details 实现 CUDA 内存管理、预处理、推理、后处理的完整流程。
 */
#include "yolo_trt.hpp"

#include <opencv2/dnn.hpp>

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <fstream>
#include <cuda_runtime_api.h>
#include <NvInfer.h>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{

// ---------------------------------------------------------------------------
//  RAII wrappers for TensorRT objects
// ---------------------------------------------------------------------------
struct YOLO_TRT::TRTContext
{
  // Logger that suppresses INFO & below
  class Logger : public nvinfer1::ILogger
  {
    void log(Severity severity, const char * msg) noexcept override
    {
      if (severity == Severity::kERROR || severity == Severity::kINTERNAL_ERROR)
        tools::logger()->error("[TensorRT] {}", msg);
      else if (severity == Severity::kWARNING)
        tools::logger()->warn("[TensorRT] {}", msg);
    }
  } logger;

  // Destructor releases all manually (order matters!)
  void * cuda_buffer{nullptr};
  cudaStream_t stream{nullptr};
  nvinfer1::IRuntime * runtime{nullptr};
  nvinfer1::ICudaEngine * engine{nullptr};
  nvinfer1::IExecutionContext * context{nullptr};
  int input_idx{-1}, output_idx{-1};
  size_t input_size{0}, output_size{0};

  ~TRTContext()
  {
    if (cuda_buffer) cudaFree(cuda_buffer);
    if (stream)      cudaStreamDestroy(stream);
    delete context;
    delete engine;
    delete runtime;
  }
};

// ---------------------------------------------------------------------------
//  Helper: read entire binary file into a vector
// ---------------------------------------------------------------------------
static std::vector<char> load_engine_file(const std::string & path)
{
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file)
    throw std::runtime_error("Cannot open TensorRT engine file: " + path);
  auto size = file.tellg();
  file.seekg(0);
  std::vector<char> buffer(size);
  file.read(buffer.data(), size);
  return buffer;
}

// ---------------------------------------------------------------------------
//  Helper: 由 4 个装甲板角点估颜色（灯条区域 B/R 比值）
// ---------------------------------------------------------------------------
// 9 类方案不含颜色，颜色由灯条 RGB 单独判定（与官方 YOLOV5 路径一致）。
// 左灯条 = 左上↔左下 (pts[0],pts[3])，右灯条 = 右上↔右下 (pts[1],pts[2])。
// 注意：tracker 会按 enemy_color 过滤 (a.color != enemy_color_ 直接丢弃)，
// 因此模糊时必须退化成 red/blue 二选一，绝不能返回 extinguish，否则目标被删光。
static Color estimate_armor_color(
  const cv::Mat & img, const std::vector<cv::Point2f> & pts, double thresh = 1.5)
{
  auto lightbar_mean = [&](cv::Point2f a, cv::Point2f b) -> cv::Scalar {
    cv::Point2f c = (a + b) * 0.5f;
    cv::Rect r(int(c.x) - 2, int(c.y) - 6, 4, 12);
    r &= cv::Rect(0, 0, img.cols, img.rows);
    if (r.empty()) return cv::Scalar(0, 0, 0);
    return cv::mean(img(r));
  };
  cv::Scalar l = lightbar_mean(pts[0], pts[3]);   // 左灯条
  cv::Scalar r = lightbar_mean(pts[1], pts[2]);   // 右灯条
  double B = (l[0] + r[0]) * 0.5;
  double R = (l[2] + r[2]) * 0.5;
  if (B > R * thresh) return Color::blue;
  if (R > B * thresh) return Color::red;
  // 模糊：退化为红蓝二选一（保证 tracker 不丢目标；仅影响优先级，不影响几何）
  return (R >= B) ? Color::red : Color::blue;
}

// ---------------------------------------------------------------------------
//  YOLO_TRT
// ---------------------------------------------------------------------------
YOLO_TRT::YOLO_TRT(const std::string & config_path, bool debug)
: debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  engine_path_     = yaml["yolo_trt_engine_path"].as<std::string>("assets/armor_pose_best.engine");
  device_          = yaml["device"].as<std::string>("GPU");
  binary_threshold_ = yaml["threshold"].as<double>(150);  // 用于 refine_armor_corners() 的二值化阈值
  min_confidence_  = yaml["min_confidence"].as<double>(0.8);
  score_threshold_ = min_confidence_;   // 让配置项 min_confidence 真正控制检测阈值
  color_filter_thresh_ = yaml["color_filter_thresh"].as<double>(1.5);  // 灯条颜色判定阈值
  use_roi_         = yaml["use_roi"].as<bool>(false);
  use_traditional_ = yaml["use_traditional"].as<bool>(true);

  int x = 0, y = 0, w = 0, h = 0;
  x = yaml["roi"]["x"].as<int>(420);
  y = yaml["roi"]["y"].as<int>(50);
  w = yaml["roi"]["width"].as<int>(600);
  h = yaml["roi"]["height"].as<int>(600);
  roi_    = cv::Rect(x, y, w, h);
  offset_ = cv::Point2f(float(x), float(y));

  save_path_ = "imgs";
  std::filesystem::create_directory(save_path_);

  // ---------- Load TensorRT engine ----------
  ctx_ = std::make_unique<TRTContext>();

  // 1. Set CUDA device (GPU = 0, or allow config)
  int cuda_device = 0;
  if (device_ == "CPU")
    tools::logger()->warn("[YOLO_TRT] device=CPU not supported, using GPU 0");
  cudaSetDevice(cuda_device);

  // 2. Create runtime
  ctx_->runtime = nvinfer1::createInferRuntime(ctx_->logger);

  // 3. Load serialised engine from file
  auto engine_data = load_engine_file(engine_path_);
  ctx_->engine = ctx_->runtime->deserializeCudaEngine(engine_data.data(), engine_data.size());

  // 4. Create execution context
  ctx_->context = ctx_->engine->createExecutionContext();

  // 5. Determine I/O bindings
  ctx_->input_idx  = ctx_->engine->getBindingIndex("images");
  ctx_->output_idx = ctx_->engine->getBindingIndex("output0");

  if (ctx_->input_idx < 0 || ctx_->output_idx < 0)
    throw std::runtime_error("TensorRT engine missing 'images' or 'output0' binding");

  // 6. Allocate pinned host + device buffers
  ctx_->input_size  = 1 * 3 * input_h_ * input_w_ * sizeof(float); // NCHW float32
  auto out_dims     = ctx_->engine->getBindingDimensions(ctx_->output_idx);
  ctx_->output_size = 1;
  for (int d = 0; d < out_dims.nbDims; ++d)
    ctx_->output_size *= out_dims.d[d];
  ctx_->output_size *= sizeof(float);

  cudaMalloc(&ctx_->cuda_buffer, ctx_->input_size + ctx_->output_size);
  cudaStreamCreate(&ctx_->stream);

  tools::logger()->info(
    "[YOLO_TRT] Loaded engine '{}' | input {} B | output {} B | {} channels",
    engine_path_, ctx_->input_size, ctx_->output_size, out_dims.d[1]);
}

YOLO_TRT::~YOLO_TRT() = default;  // unique_ptr handles cleanup

// ---------------------------------------------------------------------------
//  Preprocess: letterbox → NCHW float32 RGB (not BGR — model was trained BGR)
// ---------------------------------------------------------------------------
void YOLO_TRT::preprocess(const cv::Mat & bgr_img, float * gpu_input)
{
  // Pin memory for async H2D copy
  float * host_input = nullptr;
  cudaMallocHost(&host_input, ctx_->input_size);

  // Letterbox resize
  auto x_scale = double(input_w_) / bgr_img.cols;
  auto y_scale = double(input_h_) / bgr_img.rows;
  auto scale   = std::min(x_scale, y_scale);
  int nh       = int(bgr_img.rows * scale);
  int nw       = int(bgr_img.cols * scale);

  cv::Mat resized(nh, nw, CV_8UC3);
  cv::resize(bgr_img, resized, {nw, nh});

  cv::Mat padded(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(padded(cv::Rect(0, 0, nw, nh)));

  // Convert to NCHW float32, keeping BGR order (model was trained on BGR)
  const int h = input_h_, w = input_w_;
  for (int c = 0; c < 3; ++c)
  {
    for (int i = 0; i < h * w; ++i)
    {
      host_input[c * h * w + i] = padded.data[i * 3 + c] / 255.0f;
    }
  }

  // Async H2D copy
  cudaMemcpyAsync(gpu_input, host_input, ctx_->input_size, cudaMemcpyHostToDevice, ctx_->stream);
  cudaFreeHost(host_input);
}

// ---------------------------------------------------------------------------
//  detect
// ---------------------------------------------------------------------------
std::list<Armor> YOLO_TRT::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty())
  {
    tools::logger()->warn("[YOLO_TRT] Empty image!");
    return {};
  }

  cv::Mat bgr_img;
  if (use_roi_)
  {
    cv::Rect roi = roi_;
    if (roi.width == -1)  roi.width  = raw_img.cols;
    if (roi.height == -1) roi.height = raw_img.rows;
    bgr_img = raw_img(roi);
  }
  else
  {
    bgr_img = raw_img;
  }

  auto x_scale = double(input_w_) / bgr_img.cols;
  auto y_scale = double(input_h_) / bgr_img.rows;
  auto scale   = std::min(x_scale, y_scale);

  // 1. Preprocess (write to GPU buffer)
  float * gpu_input = static_cast<float *>(ctx_->cuda_buffer);
  preprocess(bgr_img, gpu_input);

  // 2. Inference (async, then sync)
  float * gpu_output = gpu_input + ctx_->input_size / sizeof(float);
  ctx_->context->setInputShape("images", nvinfer1::Dims4{1, 3, input_h_, input_w_});
  ctx_->context->enqueueV3(ctx_->stream);

  // 3. Download output (async)
  float * host_output = nullptr;
  cudaMallocHost(&host_output, ctx_->output_size);
  cudaMemcpyAsync(
    host_output, gpu_output, ctx_->output_size, cudaMemcpyDeviceToHost, ctx_->stream);
  cudaStreamSynchronize(ctx_->stream);

  // 4. Postprocess
  auto armors = parse(scale, host_output, raw_img, frame_count);
  cudaFreeHost(host_output);
  return armors;
}

// ---------------------------------------------------------------------------
//  postprocess (for async pipeline, receives external output buffer)
// ---------------------------------------------------------------------------
std::list<Armor> YOLO_TRT::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  // output is CV_32F with shape [channels, detections]
  // reinterpret as raw float array
  return parse(scale, output.ptr<float>(), bgr_img, frame_count);
}

// ---------------------------------------------------------------------------
//  parse  — YOLO11-Pose 解码 (ultralytics 导出, 无 NMS 烘焙)
// ---------------------------------------------------------------------------
// engine 输出张量: [1, 25, 8400]  (channels-first, 即 NCHW)
//   - 8400 = 80*80(P3) + 40*40(P4) + 20*20(P5) 三尺度 anchor 拼接
//   - 每 anchor 25 维, 通道顺序固定:
//       [0..3 ]  bbox: cx, cy, w, h        (640 空间像素, DFL+stride 已解码)
//       [4..12]  9 类分数 (one~five/sentry/outpost/base/not_armor, sigmoid 已烤, 0~1)
//       [13..24] 4 个关键点 × (x, y, vis)
//                 kpt0=左上(TL), kpt1=右上(TR), kpt2=右下(BR), kpt3=左下(BL)  ← A 序
//                 x,y 为 640 空间像素; vis 为 sigmoid 0~1
//   坐标还原: 原图像素 = 640空间坐标 / scale  (scale = letterbox 缩放比, 见 preprocess)
//   内存布局: channels-first → 第 c 通道第 r 个 anchor 的索引 = c * num_anchors + r
std::list<Armor> YOLO_TRT::parse(
  double scale, float * cpu_output, const cv::Mat & bgr_img, int frame_count)
{
  auto out_dims = ctx_->engine->getBindingDimensions(ctx_->output_idx);
  const int channels    = out_dims.nbDims >= 2 ? out_dims.d[1] : 25;
  const int num_anchors = out_dims.nbDims >= 3 ? out_dims.d[2] : 8400;

  if (channels != 25) {
    tools::logger()->error(
      "[YOLO_TRT] parse() expects 25 channels (YOLO11-Pose), got {}. "
      "Engine 必须用 armor_pose_best.onnx 构建(无 NMS 烘焙).",
      channels);
    return {};
  }

  std::vector<int> class_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  const int kNumClass = 9;
  const int kBoxCh    = 4;   // cx,cy,w,h
  const int kClsCh    = 9;   // 9 类
  const int kKptCh    = 12;  // 4 角 × (x,y,vis)
  const int kKptOff   = kBoxCh + kClsCh;  // 13

  for (int r = 0; r < num_anchors; ++r)
  {
    // ---- bbox (640 空间) ----
    const float cx = cpu_output[0 * num_anchors + r];
    const float cy = cpu_output[1 * num_anchors + r];
    const float w  = cpu_output[2 * num_anchors + r];
    const float h  = cpu_output[3 * num_anchors + r];

    // ---- 类别: 取 9 类中最大分数 (sigmoid 已烤, 直接比较) ----
    int   best_cls   = 0;
    float best_score = cpu_output[(kBoxCh + 0) * num_anchors + r];
    for (int i = 1; i < kNumClass; ++i) {
      float s = cpu_output[(kBoxCh + i) * num_anchors + r];
      if (s > best_score) { best_score = s; best_cls = i; }
    }

    if (best_score < score_threshold_) continue;

    // ---- 关键点 (A 序 TL,TR,BR,BL; 640 空间) ----
    std::vector<cv::Point2f> kpts(4);
    for (int k = 0; k < 4; ++k) {
      float kx = cpu_output[(kKptOff + k * 3 + 0) * num_anchors + r];
      float ky = cpu_output[(kKptOff + k * 3 + 1) * num_anchors + r];
      // vis = cpu_output[(kKptOff + k*3 + 2) * num_anchors + r];  // 被遮挡角点, 可选过滤
      kpts[k] = cv::Point2f(kx / float(scale), ky / float(scale));
    }

    // ---- 2D 框 (轴对齐外接矩形, 原图像素) ----
    int x  = int((cx - w * 0.5f) / scale);
    int y  = int((cy - h * 0.5f) / scale);
    int bw = int(w / scale);
    int bh = int(h / scale);

    class_ids.push_back(best_cls);
    confidences.push_back(best_score);
    boxes.emplace_back(x, y, bw, bh);
    armors_key_points.push_back(kpts);
  }

  // NMS (engine 未烘焙 NMS, 这里自己做)
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (int i : indices) {
    if (use_roi_)
      armors.emplace_back(
        class_ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    else
      armors.emplace_back(
        class_ids[i], confidences[i], boxes[i], armors_key_points[i]);
    // 颜色在 Armor 构造(含 ROI offset)之后估: 此时 points 已是原图像素坐标,
    // 与 bgr_img(原图) 一致; use_roi_ 时也不会错位。
    armors.back().color = estimate_armor_color(bgr_img, armors.back().points, color_filter_thresh_);
  }

  // Name + type 过滤 + 传统角点精修
  tmp_img_ = bgr_img;
  for (auto it = armors.begin(); it != armors.end();)
  {
    if (!check_name(*it)) { it = armors.erase(it); continue; }
    if (!check_type(*it)) { it = armors.erase(it); continue; }
    if (use_traditional_) refine_armor_corners(*it, bgr_img, binary_threshold_);
    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

// ---------------------------------------------------------------------------
//  Helpers (mirror YOLOV5 logic)
// ---------------------------------------------------------------------------
bool YOLO_TRT::check_name(const Armor & armor) const
{
  return armor.name != ArmorName::not_armor && armor.confidence > min_confidence_;
}

bool YOLO_TRT::check_type(const Armor & armor) const
{
  return (armor.type == ArmorType::small)
           ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
           : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
              armor.name != ArmorName::outpost);
}

cv::Point2f YOLO_TRT::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  return {center.x / bgr_img.cols, center.y / bgr_img.rows};
}

void YOLO_TRT::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path  = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, tmp_img_);
}

void YOLO_TRT::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors)
  {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color],
      ARMOR_NAMES[armor.name], ARMOR_TYPES[armor.type]);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }
  if (use_roi_)
    cv::rectangle(detection, roi_, {0, 255, 0}, 2);
  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("detection_trt", detection);
}

}  // namespace auto_aim
