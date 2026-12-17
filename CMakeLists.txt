# bubble_dynamics: growth of a bubble of the broken phase during a first-order phase transition,
# a scalar field coupled to a perfect fluid in spherical symmetry.
#
#   cmake -S . -B build            (CUDA is optional: field_fluid_cuda is built when nvcc is found)
#   cmake --build build -j
#   cmake --build build --target check

cmake_minimum_required(VERSION 3.26)
project(BubbleDynamics VERSION 0.1 LANGUAGES CXX)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckLanguage)
check_language(CUDA)
if (CMAKE_CUDA_COMPILER)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

find_package(OpenMP)
if (OPENMP_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

# No fused multiply-adds, on the host or on the GPU: the results follow the operation order of the
# code, and the OpenMP and CUDA programs give bit-identical results.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -ffp-contract=off>")
elseif (MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/fp:precise>)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler /fp:precise>")
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

find_package(Doxygen)

enable_testing()  # before the subdirectories, which add tests

add_subdirectory(external)
add_subdirectory(src)

if (Doxygen_FOUND)
    set(DOXYGEN_FILE_PATTERNS *.h *.c *.hpp *.cpp *.cuh *.cu)
    set(DOXYGEN_EXTENSION_MAPPING cu=C++ cuh=C++)
    set(DOXYGEN_EXCLUDE_PATTERNS */python/* */build/*)
    set(DOXYGEN_HTML_COLORSTYLE "TOGGLE")
    set(DOXYGEN_QUIET YES)
    set(DOXYGEN_GENERATE_LATEX YES)
    set(DOXYGEN_WARN_IF_UNDOCUMENTED NO)

    doxygen_add_docs(doxygen_doc ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

add_custom_target(check COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure)
add_dependencies(check thermal_functions_tests field_fluid)  # the tests run the programs: build them first
if (TARGET field_fluid_cuda)
    add_dependencies(check field_fluid_cuda)
endif()

add_subdirectory(test EXCLUDE_FROM_ALL)
