# Tests: ctest (or cmake --build build --target check) in the build folder builds what they need and runs
# them. The test build builds the programs and the unit tests of the libraries (ctest --build-and-test,
# without cleaning or running cmake again), the fixture the other tests require.
#
# For now only smoke tests: short runs of both programs that must end without an error.
# To come: unit tests of the parts of the code, and whole-program tests against the analytical
# fluid profiles of the bag model.

set(CONFIGS ${PROJECT_SOURCE_DIR}/configs)
set(RUNS ${CMAKE_CURRENT_BINARY_DIR}/runs)

# what the tests need: the programs and the unit tests of the libraries
add_custom_target(tests)
add_dependencies(tests field_fluid thermal_functions_tests)
if (TARGET field_fluid_cuda)
    add_dependencies(tests field_fluid_cuda)
endif()

add_test(NAME build
         COMMAND ${CMAKE_CTEST_COMMAND}
                 --build-and-test "${CMAKE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}"
                 --build-generator "${CMAKE_GENERATOR}"
                 --build-makeprogram "${CMAKE_MAKE_PROGRAM}"
                 --build-project "${CMAKE_PROJECT_NAME}"
                 --build-target tests
                 --build-noclean
                 --build-nocmake)
set_tests_properties(build PROPERTIES FIXTURES_SETUP build)

# unit tests, one folder per logical unit of src/
add_subdirectory(potential)
add_subdirectory(thermodynamics)
add_subdirectory(primitive_variables)

# smoke_<name>: a short run of a program, which must end without an error
function(smoke_test name)
    add_test(NAME smoke_${name} COMMAND ${ARGN})
    set_tests_properties(smoke_${name} PROPERTIES FIXTURES_REQUIRED build)
endfunction()

smoke_test(cpu_polynomial field_fluid ${CONFIGS}/polynomial_M2.cfg t_max=0.2 psteps=50 output_dir=${RUNS}/cpu_polynomial)
smoke_test(cpu_conformal field_fluid ${CONFIGS}/conformal_BL.cfg nsteps=50 psteps=25 output_dir=${RUNS}/cpu_conformal)

if (TARGET field_fluid_cuda)
    smoke_test(gpu_polynomial field_fluid_cuda ${CONFIGS}/polynomial_M2.cfg t_max=0.2 psteps=50
               output_dir=${RUNS}/gpu_polynomial)
    smoke_test(gpu_conformal field_fluid_cuda ${CONFIGS}/conformal_BL.cfg nsteps=50 psteps=25
               output_dir=${RUNS}/gpu_conformal)
endif()
