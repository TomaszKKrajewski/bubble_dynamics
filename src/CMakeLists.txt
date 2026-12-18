# The logical units, each in its folder
add_subdirectory(potential)
add_subdirectory(thermodynamics)
add_subdirectory(primitive_variables)

# The rest of the physics and the CPU time loop, shared by both programs.
add_library(bubble_core STATIC
    bounce.cpp
    evolution.cpp
    lattice.cpp
    npy.cpp
    power_throttling.cpp
    run.cpp
)
target_include_directories(bubble_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bubble_core PUBLIC potential thermodynamics primitive_variables thermal_functions)
if (OPENMP_FOUND)
    target_link_libraries(bubble_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# field_fluid: the time loop on the CPU (OpenMP)
add_executable(field_fluid field_fluid.cpp)
target_link_libraries(field_fluid PRIVATE bubble_core)

# field_fluid_cuda: the time loop on an NVIDIA GPU
if (CMAKE_CUDA_COMPILER)
    add_executable(field_fluid_cuda field_fluid_cuda.cu gpu_simulation.cu)
    target_link_libraries(field_fluid_cuda PRIVATE bubble_core)
endif()
