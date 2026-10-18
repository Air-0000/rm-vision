#!/usr/bin/env python3
# ============================================================================
# @file calib_camera.py
# @brief 相机内参标定（棋盘格，张正友法）
# @target Jetson Orin NX / 任意装了 OpenCV 的 Linux
# ----------------------------------------------------------------------------
# 用途：用一组棋盘格照片算出相机内参 camera_matrix 和畸变系数 distort_coeffs，
#       直接输出成本工程 configs/jetson_standard.yaml 可用的格式。
#
# 用法（离线，推荐：先拍一批照片放进一个目录）：
#   python3 calib_camera.py --rows 8 --cols 6 --square 0.030 \
#       --images-dir ./calib_images --out camera_intrinsics.yaml
#
# 用法（实时：插上相机，按 c 拍照，按 q 退出）：
#   python3 calib_camera.py --rows 8 --cols 6 --square 0.030 \
#       --camera 0 --out camera_intrinsics.yaml
#
# 参数：
#   --rows / --cols   棋盘格内角的行数、列数（不是格子数！是内部角点数量）
#   --square          每个格子的物理边长（米）。务必量准，否则内参尺度错。
#   --images-dir      存放棋盘格照片的目录（.jpg/.png）
#   --camera          相机设备索引（如 0 表示 /dev/video0），实时采集模式
#   --out             输出 yaml 路径（默认 camera_intrinsics.yaml）
#
# 依赖：pip install opencv-python numpy   （或 Jetson 上 apt install python3-opencv）
# ============================================================================
import argparse
import glob
import os
import sys
import cv2
import numpy as np


def collect_from_dir(image_dir, pattern_size, square):
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[1], 0:pattern_size[0]].T.reshape(-1, 2)
    objp *= square
    obj_points, img_points, imgs_used = [], [], []
    files = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) +
                   glob.glob(os.path.join(image_dir, "*.png")))
    if not files:
        print(f"[ERROR] 目录 {image_dir} 下没有 .jpg/.png 图片", file=sys.stderr)
        sys.exit(1)
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not ok:
            print(f"[SKIP] 未检测到棋盘格: {os.path.basename(f)}")
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        obj_points.append(objp)
        img_points.append(corners)
        imgs_used.append(f)
        print(f"[ OK ] {os.path.basename(f)}")
    return obj_points, img_points, imgs_used


def collect_from_camera(cam_idx, pattern_size, square):
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[1], 0:pattern_size[0]].T.reshape(-1, 2)
    objp *= square
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print(f"[ERROR] 无法打开相机索引 {cam_idx}", file=sys.stderr)
        sys.exit(1)
    obj_points, img_points = [], []
    print("实时采集：把棋盘格对准相机，按 [c] 拍照，按 [q] 结束并标定。需要 >= 15 张。")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("calib", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCorners(gray, pattern_size)
            if not ok:
                print("[SKIP] 当前帧没检测到棋盘格，换个角度再按 c")
                continue
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            obj_points.append(objp)
            img_points.append(corners)
            print(f"[ OK ] 已采集 {len(obj_points)} 张")
    cap.release()
    cv2.destroyAllWindows()
    return obj_points, img_points


def main():
    ap = argparse.ArgumentParser(description="相机内参标定（棋盘格）")
    ap.add_argument("--rows", type=int, required=True, help="棋盘格内角行数")
    ap.add_argument("--cols", type=int, required=True, help="棋盘格内角列数")
    ap.add_argument("--square", type=float, required=True, help="格子边长（米）")
    ap.add_argument("--images-dir", default=None, help="棋盘格照片目录（离线模式）")
    ap.add_argument("--camera", type=int, default=None, help="相机索引（实时模式）")
    ap.add_argument("--out", default="camera_intrinsics.yaml", help="输出 yaml")
    args = ap.parse_args()

    pattern_size = (args.rows, args.cols)
    if args.images_dir:
        obj_points, img_points, _ = collect_from_dir(args.images_dir, pattern_size, args.square)
    elif args.camera is not None:
        obj_points, img_points = collect_from_camera(args.camera, pattern_size, args.square)
    else:
        print("[ERROR] 必须指定 --images-dir 或 --camera", file=sys.stderr)
        sys.exit(1)

    if len(obj_points) < 10:
        print(f"[ERROR] 有效棋盘格照片太少（{len(obj_points)} 张），至少 10~15 张。",
              file=sys.stderr)
        sys.exit(1)

    # 用第一张图尺寸作为图像尺寸
    h, w = 0, 0
    # 重新读一张获取尺寸
    print(f"[INFO] 共 {len(obj_points)} 张，开始标定...")
    # calibrateCamera 需要图像尺寸，用一张测试图
    # 这里简单地用 obj_points 数量无关；用 cv2 需要 (w,h)
    # 通过再次读取目录第一张或 camera 不可得，改用传入任意图：用 findChessboard 时的尺寸
    # 简便做法：从 img_points 第一张推算
    h = int(img_points[0].reshape(-1, 2).max(axis=0)[1]) + 1
    w = int(img_points[0].reshape(-1, 2).max(axis=0)[0]) + 1

    rms, mtx, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)
    print(f"[INFO] 重投影 RMS 误差 = {rms:.4f} 像素（越小越好，< 1.0 通常可用）")
    if rms > 2.0:
        print("[WARN] RMS 偏大，说明照片质量差或格子边长量错，建议重拍。", file=sys.stderr)

    fx, fy = mtx[0, 0], mtx[1, 1]
    cx, cy = mtx[0, 2], mtx[1, 2]
    k1, k2, p1, p2, k3 = (dist.flatten().tolist() + [0, 0, 0, 0, 0])[:5]

    # 输出成 jetson_standard.yaml 可直接粘贴的格式
    camera_matrix_list = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
    distort_list = [k1, k2, p1, p2, k3]

    yaml_text = (
        "# 相机内参标定结果（由 scripts/calib_camera.py 生成）\n"
        "# 把下面两段分别替换进 configs/jetson_standard.yaml 的对应字段。\n"
        "camera_matrix: [" + ", ".join(f"{v:.6f}" for v in camera_matrix_list) + "]\n"
        "distort_coeffs: [" + ", ".join(f"{v:.6f}" for v in distort_list) + "]\n"
    )
    with open(args.out, "w") as f:
        f.write(yaml_text)
    print("\n" + "=" * 60)
    print(yaml_text)
    print(f"[DONE] 已写入 {args.out}")
    print("下一步：把上面的 camera_matrix / distort_coeffs 填进 "
          "configs/jetson_standard.yaml，替换 TODO 占位。")


if __name__ == "__main__":
    main()
