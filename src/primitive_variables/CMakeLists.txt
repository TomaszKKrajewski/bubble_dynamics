# primitive_variables: the conserved and the primitive variables of the plasma (variables.hpp) and the conversion
# between them, for one node on the CPU and the GPU (conserved_to_primitive.hpp; both header only) and for all nodes
# on the CPU (primitive_variables.cpp)
add_library(primitive_variables STATIC primitive_variables.cpp)
target_include_directories(primitive_variables PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(primitive_variables PUBLIC thermodynamics potential)
if (OPENMP_FOUND)
    target_link_libraries(primitive_variables PRIVATE OpenMP::OpenMP_CXX)
endif()
