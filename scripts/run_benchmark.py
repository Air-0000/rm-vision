"""Benchmark: ONNX CPU vs TensorRT FP16 (standalone, path-safe)"""
import os, sys

# Block the broken Hermes venv packages
_HV = r'C:\Users\Administrator\AppData\Local\hermes\hermes-agent\venv\Lib\site-packages'
sys.path = [p for p in sys.path if _HV not in p]
os.environ.pop('PYTHONPATH', None)

import numpy as np, cv2, time

ONNX = r'E:\Desktop\dev\sp_vision_25\assets\best2-sim.onnx'
ENGINE = r'E:\Desktop\dev\sp_vision_25\assets\best2-sim.engine'
DEMO = r'E:\Desktop\dev\sp_vision_25\assets\demo\demo.avi'
N = 200
W = 20
S = 640

def pre(img):
    h,w = img.shape[:2]
    sc = min(S/h,S/w)
    nh,nw = int(h*sc),int(w*sc)
    p = np.full((S,S,3),114,dtype=np.uint8)
    p[:nh,:nw] = cv2.resize(img,(nw,nh))
    return p.transpose(2,0,1)[np.newaxis].astype(np.float32)/255.0, sc

cap=cv2.VideoCapture(DEMO)
frames=[]
while len(frames)<N:
    r,f=cap.read()
    if not r: break
    frames.append(f)
cap.release()
print(f'{len(frames)} frames', flush=True)

# ---- ONNX CPU ----
import onnxruntime as ort
sess=ort.InferenceSession(ONNX,providers=['CPUExecutionProvider'])
nm=sess.get_inputs()[0].name
b,_=pre(frames[0])
for _ in range(W): sess.run(None,{nm:b})
ts=[]
for f in frames:
    b,_=pre(f); t0=time.perf_counter()
    sess.run(None,{nm:b}); ts.append((time.perf_counter()-t0)*1000)
a=np.mean(ts)
print(f'ONNX CPU:     {a:.2f} ms  |  {1000/a:.1f} FPS', flush=True)
ox=a

# ---- TensorRT FP16 ----
os.add_dll_directory(r'E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\lib')
import tensorrt as trt, pycuda.driver as cuda, pycuda.autoinit
logger=trt.Logger(trt.Logger.WARNING)
with open(ENGINE,'rb') as f:
    engine=trt.Runtime(logger).deserialize_cuda_engine(f.read())
ctx=engine.create_execution_context()
isize=1*3*S*S*4; osize=1*15*8400*4
di=cuda.mem_alloc(isize); do=cuda.mem_alloc(osize)
ho=np.empty(1*15*8400,dtype=np.float32)
b,_=pre(frames[0])
for _ in range(W):
    cuda.memcpy_htod(di,b.astype(np.float32))
    ctx.execute_v2([int(di),int(do)])
    cuda.memcpy_dtoh(ho,do)
ts=[]
for f in frames:
    b,_=pre(f); t0=time.perf_counter()
    cuda.memcpy_htod(di,b.astype(np.float32))
    ctx.execute_v2([int(di),int(do)])
    cuda.memcpy_dtoh(ho,do); ts.append((time.perf_counter()-t0)*1000)
a=np.mean(ts)
print(f'TensorRT FP16: {a:.2f} ms  |  {1000/a:.1f} FPS', flush=True)
print(f'\nSpeedup vs ONNX CPU: {ox/a:.1f}x', flush=True)
