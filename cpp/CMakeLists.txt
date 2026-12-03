cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(orbdos_inference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(orbdos_inference orbdos_inference.cpp)
target_link_libraries(orbdos_inference "${TORCH_LIBRARIES}")
target_include_directories(orbdos_inference PRIVATE ${TORCH_INCLUDE_DIRS})

set_property(TARGET orbdos_inference PROPERTY CXX_STANDARD 17)
