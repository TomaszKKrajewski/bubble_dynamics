# potential: the thermally corrected effective potential V_T(phi, T) of the models, on the CPU (.hpp/.cpp)
# and the GPU (.cuh): potential.hpp (the interface and make_potential), conformal/, polynomial/.
add_library(potential STATIC
    potential.cpp
    conformal/conformal_potential.cpp
    polynomial/polynomial_potential.cpp
)
# included as "potential/...", from src/ (config.hpp of make_potential is there too)
target_include_directories(potential PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(potential PUBLIC thermal_functions)
