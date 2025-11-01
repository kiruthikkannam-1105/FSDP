cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(caching_allocator)

# CUDA
find_package(CUDA REQUIRED)

# Torch
set(CMAKE_PREFIX_PATH "/usr/libtorch-shared-with-deps-2.8.0+cu126/libtorch/share/cmake/Torch/")
find_package(Torch REQUIRED)

# Include directories
include_directories(
    /home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/include
)

# Link directories for shared libraries
link_directories(
    /home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/lib
)

# Add executable
add_executable(
    cachingAllocator
    cachingAllocator.hpp
    cachingAllocator.cpp
    test.cpp
)

# Link against CUDA runtime, Torch, and OwnTensor shared library
target_link_libraries(
    cachingAllocator
    -lcudart
    "${TORCH_LIBRARIES}"
    /home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/lib/libtensor.so    # This is your libOwnTensor.so
)

# C++ standard
set_property(TARGET cachingAllocator PROPERTY CXX_STANDARD 17)
