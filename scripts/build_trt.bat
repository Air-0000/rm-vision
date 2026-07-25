@echo off
set PATH=E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\lib;E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\bin;%PATH%
cd /d E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\bin
trtexec.exe --onnx=E:\Desktop\dev\sp_vision_25\runs\train\armor_pose-2\weights\best.onnx --saveEngine=E:\Desktop\dev\sp_vision_25\assets\armor_pose.engine --fp16 --memPoolSize=workspace:2048
pause
