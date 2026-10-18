#!/usr/bin/env python3
# ============================================================================
# @file calib_handeye.py
# @brief 手眼标定（相机 → 云台外参 R_camera2gimbal / t_camera2gimbal）
# @target Jetson Orin NX / 任意装了 OpenCV 的 Linux
# ----------------------------------------------------------------------------
# 原理（eye-in-hand，相机固连在云台上）：
#   把棋盘格【固定在世界某处不动】，让云台转到 N 个不同姿态并各拍一张照片，
#   同时记录该姿态下 C 板通过串口发给视觉端的 IMU 四元数（w,x,y,z）。
#   对每张照片：
#     - solvePnP 得到  棋盘格→相机  (R_target2cam, t_target2cam)
#     - 四元数得到      云台→世界    (R_gripper2base, t=0)
#   调用 cv2.calibrateHandEye 解算  相机→云台  (R_cam2gripper, t_cam2gripper)
#   即工程里要的 R_camera2gimbal / t_camera2gimbal。
#
# 用法：
#   1) 先跑 calib_camera.py 得到 camera_intrinsics.yaml
#   2) 拍一组照片放进 ./he_photos/，并准备位姿记录文件 pose.txt：
#        每行:  <照片文件名>  <qw> <qx> <qy> <qz>
#        例:    img_0001.jpg  0.707 0.0 0.707 0.0
#        （四元数必须与 C 板发送给视觉端的 0x01 帧一致：w,x,y,z，已归一化）
#   3) 运行：
#        python3 calib_handeye.py \
#            --intrinsics camera_intrinsics.yaml \
#            --images-dir ./he_photos --pose-file pose.txt \
#            --rows 8 --cols 6 --square 0.030 \
#            --out handeye_result.yaml
#
# 依赖：pip install opencv-python numpy
#
# 注意：
#   - 姿态越多、分布越广（yaw/pitch 都覆盖），结果越准，建议 >= 15 组。
#   - 若相机正好在云台偏航轴轴线上、云台只纯旋转无平移，平移分量 t 会欠定，
#     此时 R 依然可靠，t 可用尺子量（相机相对云台中心的偏移）作为初值核对。
# ============================================================================
import argparse
import glob
import os
import re
import sys
import cv2
import numpy as np


def parse_list_file(path, key):
    """从 calib_camera.py 生成的 yaml 风格文件里抠出 key: [a, b, c, ...] 列表。"""
    with open(path) as f:
        text = f.read()
    m = re.search(key + r"\s*:\s*\[([^\]]*)\]", text)
    if not m:
        raise RuntimeError(f"在 {path} 中找不到 {key}")
    return [float(x) for x in m.group(1).split(",") if x.strip() != ""]


def quat_to_rotmat(qw, qx, qy, qz):
    """(w,x,y,z) 四元数 → 3x3 旋转矩阵（与 Eigen Quaterniond(w,x,y,z).toRotationMatrix() 一致）。"""
    w, x, y, z = qw, qx, qy, qz
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return R


def main():
    ap = argparse.ArgumentParser(description="手眼标定（相机→云台）")
    ap.add_argument("--intrinsics", required=True, help="calib_camera.py 输出的 yaml")
    ap.add_argument("--images-dir", required=True, help="棋盘格照片目录")
    ap.add_argument("--pose-file", required=True,
                    help="位姿记录：每行 <文件名> <qw> <qx> <qy> <qz>")
    ap.add_argument("--rows", type=int, required=True, help="棋盘格内角行数")
    ap.add_argument("--cols", type=int, required=True, help="棋盘格内角列数")
    ap.add_argument("--square", type=float, required=True, help="格子边长（米）")
    ap.add_argument("--out", default="handeye_result.yaml", help="输出 yaml")
    ap.add_argument("--euler", action="store_true",
                    help="pose-file 用 'yaw pitch roll'(度) 而非四元数")
    args = ap.parse_args()

    # 内参
    cm = parse_list_file(args.intrinsics, "camera_matrix")
    dc = parse_list_file(args.intrinsics, "distort_coeffs")
    mtx = np.array(cm, dtype=np.float64).reshape(3, 3)
    dist = np.array(dc, dtype=np.float64).reshape(-1, 1)

    pattern_size = (args.rows, args.cols)
    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    objp *= args.square

    R_g2w_list, t_g2w_list, R_t2c_list, t_t2c_list = [], [], [], []

    with open(args.pose_file) as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for ln in lines:
        parts = ln.split()
        fname = parts[0]
        vals = [float(v) for v in parts[1:]]
        img_path = os.path.join(args.images_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[SKIP] 找不到图片: {img_path}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not ok:
            print(f"[SKIP] 检测不到棋盘格: {fname}")
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        ok_pnp, rvec, tvec = cv2.solvePnP(objp, corners, mtx, dist)
        if not ok_pnp:
            print(f"[SKIP] solvePnP 失败: {fname}")
            continue
        R_cb, _ = cv2.Rodrigues(rvec)  # 棋盘格→相机

        # 云台→世界（来自 IMU）
        if args.euler:
            yaw, pitch, roll = np.radians(vals[0]), np.radians(vals[1]), np.radians(vals[2])
            Rg = (np.eye(3)
                  @ np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                  @ np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
                  @ np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]))
        else:
            Rg = quat_to_rotmat(*vals)

        R_g2w_list.append(Rg.astype(np.float64))
        t_g2w_list.append(np.zeros((3, 1), np.float64))
        R_t2c_list.append(R_cb.astype(np.float64))
        t_t2c_list.append(tvec.astype(np.float64))
        print(f"[ OK ] {fname}")

    n = len(R_g2w_list)
    if n < 5:
        print(f"[ERROR] 有效姿态太少（{n} 组），至少 5 组，建议 >= 15。", file=sys.stderr)
        sys.exit(1)
    print(f"[INFO] 共 {n} 组有效姿态，解算手眼...")

    R_c2g = np.eye(3)
    t_c2g = np.zeros((3, 1))
    try:
        R_c2g, t_c2g = cv2.calibrateHandEye(
            R_g2w_list, t_g2w_list, R_t2c_list, t_t2c_list,
            R_c2g, t_c2g, cv2.CALIB_HAND_EYE_TSAI)
    except Exception as e:
        print(f"[ERROR] calibrateHandEye 失败: {e}", file=sys.stderr)
        sys.exit(1)

    # 输出：R 行主序 9 元素，t 3 元素
    R_list = R_c2g.flatten().tolist()
    t_list = t_c2g.flatten().tolist()
    yaml_text = (
        "# 手眼标定结果（由 scripts/calib_handeye.py 生成）\n"
        "# 把下面两段分别替换进 configs/jetson_standard.yaml 的对应字段。\n"
        "R_camera2gimbal: [" + ", ".join(f"{v:.8f}" for v in R_list) + "]\n"
        "t_camera2gimbal: [" + ", ".join(f"{v:.8f}" for v in t_list) + "]\n"
    )
    with open(args.out, "w") as f:
        f.write(yaml_text)
    print("\n" + "=" * 60)
    print(yaml_text)
    print(f"[DONE] 已写入 {args.out}")
    print("下一步：把 R_camera2gimbal / t_camera2gimbal 填进 "
          "configs/jetson_standard.yaml，替换 TODO 占位。")


if __name__ == "__main__":
    main()
