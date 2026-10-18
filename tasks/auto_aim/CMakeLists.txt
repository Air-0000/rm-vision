cmake_minimum_required(VERSION 3.16)

# ── TensorRT (Jetson JetPack 自带，x86 可选) ──────────────────────────────────
if(WIN32)
  set(TensorRT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/TensorRT/lib" CACHE PATH "TensorRT library path (Windows)")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  set(TensorRT_DIR "/usr/lib/aarch64-linux-gnu" CACHE PATH "TensorRT library path (Jetson)")
else()
  set(TensorRT_DIR "/usr/lib/x86_64-linux-gnu" CACHE PATH "TensorRT library path (Linux)")
endif()

find_package(CUDA QUIET)
find_library(NVINFER_LIB nvinfer PATHS ${TensorRT_DIR} /usr/local/cuda/lib64)
find_library(NVONNXPARSER_LIB nvonnxparser PATHS ${TensorRT_DIR} /usr/local/cuda/lib64)

add_subdirectory(planner/tinympc)

set(AUTO_AIM_SRCS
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
    refine_armor.cpp
    multithread/commandgener.cpp
    planner/planner.cpp
    planner/quintic_planner.cpp
)

if(CUDA_FOUND AND NVINFER_LIB AND NVONNXPARSER_LIB)
    message(STATUS "TensorRT enabled — found nvinfer at ${NVINFER_LIB}")
    add_compile_definitions(USE_TENSORRT)
    list(APPEND AUTO_AIM_SRCS yolos/yolo_trt.cpp)
else()
    message(STATUS "TensorRT (nvinfer) not found — skipping yolo_trt (compile on Jetson to enable)")
endif()

add_library(auto_aim OBJECT ${AUTO_AIM_SRCS})
target_link_libraries(auto_aim io tinympcstatic)

if(CUDA_FOUND AND NVINFER_LIB AND NVONNXPARSER_LIB)
    target_include_directories(auto_aim PRIVATE ${CUDA_INCLUDE_DIRS})
    target_link_libraries(auto_aim ${NVINFER_LIB} ${NVONNXPARSER_LIB} ${CUDA_LIBRARIES})
    if(CUDA_cuda_LIBRARY)
        target_link_libraries(auto_aim ${CUDA_cuda_LIBRARY})
    endif()
    if(CUDA_cudart_LIBRARY)
        target_link_libraries(auto_aim ${CUDA_cudart_LIBRARY})
    endif()
endif()
