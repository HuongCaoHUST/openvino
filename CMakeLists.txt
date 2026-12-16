cmake_minimum_required(VERSION 3.15)
project(yolo_openvino CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenCV REQUIRED)

add_executable(yolo_ov main.cpp yolo_detector.cpp)
target_include_directories(yolo_ov PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_ov PRIVATE openvino::runtime ${OpenCV_LIBS})
