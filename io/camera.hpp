/**
 * @file camera.hpp
 * @brief 工业相机抽象接口与工厂类
 * @details 定义了统一的相机采集接口（CameraBase）和工厂类（Camera）。
 *          支持海康机器人（HikRobot）和迈德威视（MindVision）两种相机。
 *
 * 管线位置：主循环步骤 1（图像采集）
 *
 * 当前支持的 camera_name：
 *   - "hikrobot"   → 海康机器人 SDK（MVS）
 *   - "mindvision" → 迈德威视 SDK
 *
 * @note 若需新增相机品牌，只需：
 *       1. 在 io/ 下新建目录，实现 CameraBase 接口
 *       2. 在 camera.cpp 的工厂中添加分支
 */

#ifndef IO__CAMERA_HPP
#define IO__CAMERA_HPP

#include <chrono>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

namespace io
{

/**
 * @brief 相机抽象基类
 * @details 所有相机驱动必须继承此类并实现 read() 方法。
 */
class CameraBase
{
public:
  virtual ~CameraBase() = default;

  /**
   * @brief 采集一帧图像
   * @param[out] img       输出 BGR 图像
   * @param[out] timestamp 采集时间戳（steady_clock）
   */
  virtual void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) = 0;
};

/**
 * @brief 相机工厂类
 * @details 根据配置文件中的 camera_name 字段自动创建对应的相机驱动实例。
 */
class Camera
{
public:
  /**
   * @brief 构造函数
   * @param[in] config_path YAML 配置文件路径
   * @throws std::runtime_error 如果 camera_name 未知
   */
  Camera(const std::string & config_path);

  /**
   * @brief 采集一帧图像（委托给具体驱动）
   * @param[out] img       BGR 图像
   * @param[out] timestamp 采集时间戳
   */
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);

private:
  std::unique_ptr<CameraBase> camera_;  ///< 具体相机驱动实例
};

}  // namespace io

#endif  // IO__CAMERA_HPP
