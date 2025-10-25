cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(flatParameterProject)

# ------------------ Paths ------------------
set(CMAKE_PREFIX_PATH "/usr/libtorch-shared-with-deps-2.8.0+cu126")  # LibTorch path

# ------------------ Find packages ------------------
find_package(Torch REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 REQUIRED)

# ------------------ Include directories ------------------
include_directories(${Python3_INCLUDE_DIRS} ${pybind11_INCLUDE_DIRS})

# ------------------ Create Python module ------------------
add_library(py_flatparameter MODULE
    py_flatparameter.cpp
    flatParameter.cpp
    /home/blu-bridge015/Desktop/parallelism/Tensor-Parallelism/CudaFunctions.cpp
    /home/blu-bridge015/Desktop/parallelism/process_group/processGroup.cpp
)

# ------------------ Link libraries ------------------
target_link_libraries(py_flatparameter PRIVATE "${TORCH_LIBRARIES}" ${Python3_LIBRARIES})

# ------------------ Compiler settings ------------------
set_property(TARGET py_flatparameter PROPERTY CXX_STANDARD 17)

# Fix naming on some platforms to ensure it ends with .so
set_target_properties(py_flatparameter PROPERTIES PREFIX "")

# For CUDA
find_package(CUDA)
if(CUDA_FOUND)
    enable_language(CUDA)
endif()
