# thermodynamics: the equation of state of the plasma from V_T, the same for every model; header only, for the
# CPU and the GPU
add_library(thermodynamics INTERFACE)
target_include_directories(thermodynamics INTERFACE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(thermodynamics INTERFACE potential)
