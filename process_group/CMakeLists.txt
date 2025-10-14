cmake_minimum_required(VERSION 3.18)
project(NCCLExample LANGUAGES CXX CUDA)

# Set C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# ------------------- Find CUDA -------------------
find_package(CUDAToolkit REQUIRED)  # modern CMake, provides CUDA_INCLUDE_DIRS and CUDA_LIBRARIES

# ------------------- Find NCCL -------------------
# Assuming NCCL is installed in /usr/local/lib
find_library(NCCL_LIB nccl HINTS /usr/local/lib /usr/lib)

if(NOT NCCL_LIB)
    message(FATAL_ERROR "NCCL library not found! Make sure it is installed in /usr/local/lib or /usr/lib")
else()
    message(STATUS "Found NCCL: ${NCCL_LIB}")
endif()

# ------------------- Include directories -------------------
include_directories(
    ${CUDAToolkit_INCLUDE_DIRS}  # for cuda_runtime.h
    ${CMAKE_CURRENT_SOURCE_DIR}  # your headers like components.h
)

# ------------------- Add executable -------------------
add_executable(process_group
    processGroup.cpp
)

# ------------------- Link libraries -------------------
target_link_libraries(process_group
    CUDA::cudart 
    ${CUDAToolkit_LIBRARIES}  # links CUDA runtime
    ${NCCL_LIB}               # links NCCL
    pthread                    # needed for multi-threading / NCCL internal
)
