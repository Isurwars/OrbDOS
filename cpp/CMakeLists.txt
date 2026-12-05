cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(orbdos_inference CXX)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
    message(FATAL_ERROR "In-source builds are not allowed. Use a separate build directory.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Fallback to workspace .venv PyTorch when Torch_DIR is not resolved
if(NOT Torch_DIR)
    set(_VENV_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/bin/python")
    if(NOT EXISTS "${_VENV_PYTHON}")
        set(_VENV_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../.venv/Scripts/python.exe")
    endif()
    if(EXISTS "${_VENV_PYTHON}")
        execute_process(
            COMMAND "${_VENV_PYTHON}" -c "import torch; print(torch.utils.cmake_prefix_path)"
            OUTPUT_VARIABLE _VENV_TORCH_CMAKE_PREFIX
            RESULT_VARIABLE _VENV_TORCH_RESULT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_VENV_TORCH_RESULT EQUAL 0 AND EXISTS "${_VENV_TORCH_CMAKE_PREFIX}")
            list(APPEND CMAKE_PREFIX_PATH "${_VENV_TORCH_CMAKE_PREFIX}")
            message(STATUS "OrbDOS: Appended .venv Torch CMake prefix: ${_VENV_TORCH_CMAKE_PREFIX}")
        endif()
    endif()
endif()

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(orbdos_inference orbdos_inference.cpp)
target_link_libraries(orbdos_inference PRIVATE "${TORCH_LIBRARIES}")
target_include_directories(orbdos_inference PRIVATE ${TORCH_INCLUDE_DIRS})

set_property(TARGET orbdos_inference PROPERTY CXX_STANDARD 17)
