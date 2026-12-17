# Tests: cmake --build build --target check
#
# For now only smoke tests: short runs of both programs that must end without an error.
# To come: unit tests of the parts of the code, and whole-program tests against the analytical
# fluid profiles of the bag model.

set(CONFIGS ${PROJECT_SOURCE_DIR}/configs)
set(RUNS ${CMAKE_CURRENT_BINARY_DIR}/runs)

add_test(NAME smoke_cpu_polynomial
         COMMAND field_fluid ${CONFIGS}/polynomial_M2.cfg t_max=0.2 psteps=50 output_dir=${RUNS}/cpu_polynomial)
add_test(NAME smoke_cpu_conformal
         COMMAND field_fluid ${CONFIGS}/conformal_BL.cfg nsteps=50 psteps=25 output_dir=${RUNS}/cpu_conformal)

if (TARGET field_fluid_cuda)
    add_test(NAME smoke_gpu_polynomial
             COMMAND field_fluid_cuda ${CONFIGS}/polynomial_M2.cfg t_max=0.2 psteps=50 output_dir=${RUNS}/gpu_polynomial)
    add_test(NAME smoke_gpu_conformal
             COMMAND field_fluid_cuda ${CONFIGS}/conformal_BL.cfg nsteps=50 psteps=25 output_dir=${RUNS}/gpu_conformal)
endif()
