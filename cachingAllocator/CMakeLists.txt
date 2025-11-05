cmake_minimum_required(VERSION 3.18)
project(caching_allocator LANGUAGES CXX)

# Force the CUDA 12 toolkit root BEFORE configure:
#   export CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.6
find_package(CUDA REQUIRED)

set(CMAKE_PREFIX_PATH "/usr/libtorch-shared-with-deps-2.8.0+cu126/libtorch/share/cmake/Torch/")
find_package(Torch REQUIRED)

include_directories(/home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/include)
link_directories(/home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/lib)

add_executable(cachingAllocator
  cachingAllocator.hpp
  cachingAllocator.cpp
  test.cpp
)

# Use the cudart that CMake found in CUDA 12:
target_link_libraries(cachingAllocator
  PRIVATE
    "${CUDA_cudart_LIBRARY}"
    "${TORCH_LIBRARIES}"
    /home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/lib/libtensor.so
)

set_property(TARGET cachingAllocator PROPERTY CXX_STANDARD 17)

# RPATH
get_filename_component(_cuda_lib_dir "${CUDA_cudart_LIBRARY}" DIRECTORY)
set_target_properties(cachingAllocator PROPERTIES
  BUILD_RPATH "${_cuda_lib_dir};/home/blu-bridge015/Desktop/parallelism/Tensor-Implementations/lib"
  INSTALL_RPATH "${_cuda_lib_dir};\$ORIGIN"
)
