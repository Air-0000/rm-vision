"""
sp_vision_25 Inference Benchmark
================================
Compares ONNX Runtime (CPU) vs TensorRT (FP16).

Usage:
  # Activate conda env first:
  conda activate aic2026
  
  # Run benchmark:
  python scripts/benchmark.py -m assets/best2-sim.onnx -i assets/demo/demo.avi -n 200

  # Or with TensorRT engine:
  python scripts/benchmark.py -m assets/best2-sim.onnx -e assets/best2-sim.engine -i assets/demo/demo.avi -n 200

Requires:
  pip install onnxruntime opencv-python numpy
  # For TensorRT:
  pip install tensorrt pycuda
  # And add TensorRT lib to PATH:
  set PATH=E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\lib;%PATH%
"""

import argparse
import time
import cv2
import numpy as np
import os
from pathlib import Path


def preprocess(img, input_size=640):
    h, w = img.shape[:2]
    scale = min(input_size / h, input_size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    padded[:nh, :nw] = resized
    blob = padded.transpose(2, 0, 1).astype(np.float32) / 255.0
    return blob[np.newaxis], scale


def benchmark_onnx(model_path, frames, warmup=20):
    import onnxruntime as ort
    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    in_name = sess.get_inputs()[0].name

    blob, _ = preprocess(frames[0])
    for _ in range(warmup):
        sess.run(None, {in_name: blob})

    times = []
    for f in frames:
        b, _ = preprocess(f)
        t0 = time.perf_counter()
        sess.run(None, {in_name: b})
        times.append((time.perf_counter() - t0) * 1000)

    avg = np.mean(times)
    return {'avg_ms': float(avg), 'fps': 1000.0 / avg, 'times': times}


def benchmark_tensorrt(engine_path, frames, warmup=20):
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit

    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()

    inp_size = 1 * 3 * 640 * 640 * 4  # float32
    out_size = 1 * 15 * 8400 * 4
    d_in = cuda.mem_alloc(inp_size)
    d_out = cuda.mem_alloc(out_size)
    h_out = np.empty(1 * 15 * 8400, dtype=np.float32)

    b, _ = preprocess(frames[0])
    for _ in range(warmup):
        cuda.memcpy_htod(d_in, b.astype(np.float32))
        ctx.execute_v2([int(d_in), int(d_out)])
        cuda.memcpy_dtoh(h_out, d_out)

    times = []
    for f in frames:
        b, _ = preprocess(f)
        t0 = time.perf_counter()
        cuda.memcpy_htod(d_in, b.astype(np.float32))
        ctx.execute_v2([int(d_in), int(d_out)])
        cuda.memcpy_dtoh(h_out, d_out)
        times.append((time.perf_counter() - t0) * 1000)

    avg = np.mean(times)
    return {'avg_ms': float(avg), 'fps': 1000.0 / avg, 'times': times}


def main():
    parser = argparse.ArgumentParser(description='Inference backend benchmark')
    parser.add_argument('-m', '--model', default='assets/best2-sim.onnx')
    parser.add_argument('-e', '--engine', default=None)
    parser.add_argument('-i', '--input', default='assets/demo/demo.avi')
    parser.add_argument('-n', '--num-frames', type=int, default=200)
    parser.add_argument('--warmup', type=int, default=20)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.input)
    frames = []
    while len(frames) < args.num_frames:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()
    print(f'Loaded {len(frames)} frames')

    results = {}

    # ONNX CPU
    if Path(args.model).exists():
        try:
            r = benchmark_onnx(args.model, frames, args.warmup)
            results['ONNX CPU'] = r
            print(f'ONNX CPU:     {r["avg_ms"]:.2f} ms  |  {r["fps"]:.1f} FPS')
        except Exception as e:
            print(f'ONNX CPU FAILED: {e}')

    # TensorRT
    engine = args.engine or str(Path(args.model).with_suffix('.engine'))
    if Path(engine).exists():
        try:
            r = benchmark_tensorrt(engine, frames, args.warmup)
            results['TensorRT FP16'] = r
            print(f'TensorRT FP16: {r["avg_ms"]:.2f} ms  |  {r["fps"]:.1f} FPS')
        except Exception as e:
            print(f'TensorRT FAILED: {e}')

    # Summary
    if len(results) >= 2:
        names = list(results.keys())
        speedup = results[names[0]]['avg_ms'] / results[names[1]]['avg_ms']
        print(f'\nSpeedup ({names[0]} vs {names[1]}): {speedup:.1f}x')
    elif len(results) == 1:
        print(f'\nOnly one backend available ({list(results.keys())[0]})')


if __name__ == '__main__':
    main()
