cmake_minimum_required(VERSION 3.16)

if(EXISTS "/opt/intel/openvino_2024.6.0/runtime/cmake")
    set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake")
endif()

find_package(OpenVINO QUIET COMPONENTS Runtime)

if(OpenVINO_FOUND)
    message(STATUS "OpenVINO found — building omniperception")
    add_library(omniperception OBJECT 
        decider.cpp
        perceptron.cpp
    )
    target_link_libraries(omniperception openvino::runtime)
else()
    message(STATUS "OpenVINO not found — skipping omniperception")
    add_library(omniperception INTERFACE)
endif()