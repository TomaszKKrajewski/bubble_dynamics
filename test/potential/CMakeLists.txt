# Unit tests of the potential (src/potential), one folder per model like the sources:
# test_<model>_potential (CPU) and, with CUDA, test_<model>_potential_gpu.

# potential_test(<model> <name> <extension>): <model>/<name>.<extension>, run as the test potential.<name>
function(potential_test model name extension)
    add_executable(${name} ${model}/${name}.${extension})
    target_link_libraries(${name} PRIVATE potential)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/test)
    if (extension STREQUAL "cu")
        target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    endif()
    add_dependencies(tests ${name})
    add_test(NAME potential.${name} COMMAND ${name})
    set_tests_properties(potential.${name} PROPERTIES FIXTURES_REQUIRED build)
endfunction()

foreach (model polynomial conformal)
    potential_test(${model} test_${model}_potential cpp)
    if (CMAKE_CUDA_COMPILER)
        potential_test(${model} test_${model}_potential_gpu cu)
    endif()
endforeach()
