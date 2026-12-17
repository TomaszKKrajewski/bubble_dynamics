# CUDA build of field_fluid (untested: the development machine has no CMake; use build.ps1 or build.sh).
#   cmake -S cuda -B cuda/build [-DCMAKE_CUDA_ARCHITECTURES=86] && cmake --build cuda/build --config Release
cmake_minimum_required(VERSION 3.24)
project(field_fluid_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CPP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/src)
file(GLOB CPP_SOURCES ${CPP_SRC}/*.cpp)
list(REMOVE_ITEM CPP_SOURCES ${CPP_SRC}/main.cpp)
add_executable(field_fluid_cuda
  src/main.cpp src/gpu_model.cpp src/gpu_simulation.cu ${CPP_SOURCES})
target_include_directories(field_fluid_cuda PRIVATE ${CPP_SRC} src)
set_target_properties(field_fluid_cuda PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(field_fluid_cuda PRIVATE OpenMP::OpenMP_CXX)
endif()

# no fused multiply-adds, on the GPU (--fmad=false) or the host
target_compile_options(field_fluid_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(field_fluid_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
                                                  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
elseif(MSVC)
  target_compile_options(field_fluid_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>
                                                  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/fp:precise>)
endif()
