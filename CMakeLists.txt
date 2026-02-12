cmake_minimum_required(VERSION 3.10)
project(yoloe_node LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

message(STATUS "Current build type: ${CMAKE_BUILD_TYPE}")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -Wall -g -pthread")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g -pthread -march=native -ffast-math -funroll-loops")


list(APPEND CMAKE_PREFIX_PATH "/opt/libtorch/share/cmake/Torch")
set(Torch_DIR "/opt/libtorch/share/cmake/Torch")
set(Torch_LIB_DIR "/usr/local/cuda-12.9/targets/x86_64-linux/lib")

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)

find_library(CUPTI_LIB NAMES cupti
    HINTS
    ${Torch_LIB_DIR}
)

include_directories(
    ${TORCH_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${fmt_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/include
)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)
add_executable(${PROJECT_NAME} main.cpp
    src/yolo/yolo_infer.cpp
    src/common/utils.cpp
)

target_link_libraries(${PROJECT_NAME} PUBLIC
    ${TORCH_LIBRARIES}
    ${OpenCV_LIBS}
    ${CUPTI_LIB}
    fmt::fmt
)