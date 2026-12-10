# CMakeLists.txt - build recipe for the CFAR project.
cmake_minimum_required(VERSION 3.28)

# Compile GPU code for the RTX 5070 (Blackwell, compute capability 12.0).
# Must be set BEFORE project(), or CMake picks its own default.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

project(cfar_gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# OpenMP: spreads loops across CPU cores.
find_package(OpenMP REQUIRED COMPONENTS CXX)
# CUDA runtime library (cudaMalloc, cudaMemcpy, ...).
find_package(CUDAToolkit REQUIRED)

# Optional: print register / local-memory use of each kernel while compiling
#   cmake -S . -B C:\Builds\cfar-gpu -DCFAR_PTXAS_VERBOSE=ON
option(CFAR_PTXAS_VERBOSE "Show ptxas register/local-memory report for CUDA kernels" OFF)

# cfar_core: the shared library of project code (used by the program AND the tests).
add_library(cfar_core STATIC
  src/generator.cpp
  src/io.cpp
  src/cfar.cpp
  src/evaluate.cpp
)
target_include_directories(cfar_core PUBLIC include)
target_link_libraries(cfar_core PUBLIC OpenMP::OpenMP_CXX)

# cfar_cuda: the GPU kernels. No --use_fast_math: GPU results must match the CPU exactly.
# -lineinfo lets Nsight Compute show which source line is slow (does not change the code).
add_library(cfar_cuda STATIC src/cuda_cfar.cu)
target_link_libraries(cfar_cuda PUBLIC cfar_core CUDA::cudart)
target_compile_options(cfar_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
if(CFAR_PTXAS_VERBOSE)
  target_compile_options(cfar_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
endif()

# cfar: the command-line program.
add_executable(cfar src/main.cpp)
target_link_libraries(cfar PRIVATE cfar_core cfar_cuda)

# cfar_tests: automatic checks. Run with:  ctest --test-dir <build folder> --output-on-failure
add_executable(cfar_tests tests/test_main.cpp)
target_link_libraries(cfar_tests PRIVATE cfar_core)
enable_testing()
add_test(NAME cfar_tests COMMAND cfar_tests)

# cfar_gpu_tests: every CUDA kernel must give the same mask as the CPU reference.
add_executable(cfar_gpu_tests tests/test_gpu.cpp)
target_link_libraries(cfar_gpu_tests PRIVATE cfar_core cfar_cuda)
add_test(NAME cfar_gpu_tests COMMAND cfar_gpu_tests)

# Phase 0 toolchain test (kept as a quick GPU sanity check).
add_executable(hello_cuda src/hello_cuda.cu)
