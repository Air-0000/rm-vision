@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

REM ====== TensorRT Benchmark Runner ======
REM Run this in a regular cmd.exe window (not bash)

REM ---- Config ----
set ONNX=E:\Desktop\dev\sp_vision_25\assets\best2-sim.onnx
set ENGINE=E:\Desktop\dev\sp_vision_25\assets\best2-sim.engine
set DEMO=E:\Desktop\dev\sp_vision_25\assets\demo\demo.avi
set TRT_LIB=E:\Download\Compressed\TensorRT-10.9.0.34.Windows.win10.cuda-12.8\TensorRT-10.9.0.34\lib
set PYTHON=D:\Environment\anaconda3\envs\aic2026\python.exe
set SCRIPT=E:\Desktop\dev\sp_vision_25\scripts\run_benchmark_clean.py

REM ---- Add TensorRT DLL to PATH ----
set PATH=%TRT_LIB%;%PATH%

echo ========================================
echo  TensorRT Inference Benchmark
echo ========================================
echo ONNX:  %ONNX%
echo ENGINE:%ENGINE%
echo DEMO:  %DEMO%
echo PYTHON:%PYTHON%
echo ========================================
echo.

REM ---- Run benchmark ----
%PYTHON% %SCRIPT%
if %ERRORLEVEL% neq 0 (
    echo.
    echo FAILED with error code %ERRORLEVEL%
    pause
)
