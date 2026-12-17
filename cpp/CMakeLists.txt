cmake_minimum_required(VERSION 3.14)
project(field_fluid LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

file(GLOB SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
add_executable(field_fluid ${SOURCES})
set_target_properties(field_fluid PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(field_fluid PRIVATE OpenMP::OpenMP_CXX)
endif()

# no fused multiply-adds, so results follow the Python/Cython operation order
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(field_fluid PRIVATE -ffp-contract=off -Wall -Wextra)
elseif(MSVC)
  target_compile_options(field_fluid PRIVATE /fp:precise /W3 /permissive-)
endif()
