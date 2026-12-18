# Unit tests of the conversion to primitive variables (src/primitive_variables): test_conserved_to_primitive (CPU) and,
# with CUDA, test_conserved_to_primitive_gpu.

# primitive_variables_test(<name> <extension>): <name>.<extension>, run as the test primitive_variables.<name>
function(primitive_variables_test name extension)
    add_executable(${name} ${name}.${extension})
    target_link_libraries(${name} PRIVATE primitive_variables)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/test)
    if (extension STREQUAL "cu")
        target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    endif()
    add_dependencies(tests ${name})
    add_test(NAME primitive_variables.${name} COMMAND ${name})
    set_tests_properties(primitive_variables.${name} PROPERTIES FIXTURES_REQUIRED build)
endfunction()

primitive_variables_test(test_conserved_to_primitive cpp)
if (CMAKE_CUDA_COMPILER)
    primitive_variables_test(test_conserved_to_primitive_gpu cu)
endif()
