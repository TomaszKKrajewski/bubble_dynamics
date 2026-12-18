# Unit tests of the thermodynamics (src/thermodynamics): test_equation_of_state (CPU) and, with CUDA,
# test_equation_of_state_gpu.

# thermodynamics_test(<name> <extension>): <name>.<extension>, run as the test thermodynamics.<name>
function(thermodynamics_test name extension)
    add_executable(${name} ${name}.${extension})
    target_link_libraries(${name} PRIVATE thermodynamics potential)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/test)
    if (extension STREQUAL "cu")
        target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    endif()
    add_dependencies(tests ${name})
    add_test(NAME thermodynamics.${name} COMMAND ${name})
    set_tests_properties(thermodynamics.${name} PROPERTIES FIXTURES_REQUIRED build)
endfunction()

thermodynamics_test(test_equation_of_state cpp)
if (CMAKE_CUDA_COMPILER)
    thermodynamics_test(test_equation_of_state_gpu cu)
endif()
