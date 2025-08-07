cmake_minimum_required(VERSION 3.5.0)
project(lidar2cam VERSION 0.1.0 LANGUAGES C CXX)


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Debug)
add_compile_options(-w)



# 
find_package(yaml-cpp REQUIRED)
find_package(PCL REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(torch_cpp REQUIRED)
find_package(Ceres REQUIRED)
find_package(spdlog REQUIRED)

if(NOT torch_cpp_FOUND)
  message(FATAL_ERROR "The torch_cpp library could not be found.")
elseif(torch_cpp_FOUND) 
  message(STATUS "Found torch_cpp library.")
endif()

#
include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${YAML_CPP_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${torch_cpp_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
)

add_executable(lidar2cam 
  main.cpp
  src/utils.cpp
)

target_link_libraries(lidar2cam
  ${YAML_CPP_LIBRARIES}
  ${PCL_LIBRARIES}
  ${EIGEN3_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${CERES_LIBRARIES}
  torch_cpp
  spdlog::spdlog_header_only
)
