cmake_minimum_required(VERSION 3.4.1)
project(cliprknn)

# rknn_api.h 所在目录
include_directories(src/main/cpp)

add_library(
        cliprknn
        SHARED
        src/main/cpp/clip_encoder.cpp)

find_library(log-lib log)

# librknnrt.so 随 APK 打包，产物在 lib/<abi>/ 下，运行时可直接加载
target_link_libraries(
        cliprknn
        ${CMAKE_SOURCE_DIR}/src/main/jniLibs/${ANDROID_ABI}/librknnrt.so
        ${log-lib})
