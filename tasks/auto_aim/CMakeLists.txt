cmake_minimum_required(VERSION 3.16)

# ── TensorRT (必选，Jetson JetPack 自带) ──────────────────────────────────────
if(WIN32)
  set(TensorRT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/TensorRT/lib" CACHE PATH "TensorRT library path (Windows)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  # Jetson: TensorRT from JetPack (apt path)
  set(TensorRT_DIR "/usr/lib/aarch64-linux-gnu" CACHE PATH "TensorRT library path (Jetson)")
else()
  # x86 Linux (NUC)
  set(TensorRT_DIR "/usr/lib/x86_64-linux-gnu" CACHE PATH "TensorRT library path (Linux)")
endif()
find_package(CUDA REQUIRED)
find_library(NVINFER_LIB nvinfer REQUIRED PATHS ${TensorRT_DIR})
find_library(NVONNXPARSER_LIB nvonnxparser REQUIRED PATHS ${TensorRT_DIR})
message(STATUS "TensorRT enabled — found nvinfer at ${NVINFER_LIB}")
add_compile_definitions(USE_TENSORRT)

add_subdirectory(planner/tinympc)

add_library(auto_aim OBJECT 
    armor.cpp
    anti_spinner.cpp
    classifier.cpp 
    detector.cpp
    solver.cpp
    aimer.cpp
    target.cpp
    tracker.cpp
    voter.cpp
    shooter.cpp
    yolo.cpp
    yolos/yolo_trt.cpp
    multithread/commandgener.cpp
    planner/planner.cpp
    planner/quintic_planner.cpp
)

# 基础链接
target_link_libraries(auto_aim io tinympcstatic)

# TensorRT 链接
target_include_directories(auto_aim PRIVATE ${CUDA_INCLUDE_DIRS})
target_link_libraries(auto_aim ${NVINFER_LIB} ${NVONNXPARSER_LIB} ${CUDA_LIBRARIES})
target_link_libraries(auto_aim ${CUDA_cuda_LIBRARY} ${CUDA_cudart_LIBRARY})
