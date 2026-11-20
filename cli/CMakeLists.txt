add_executable(mcpricer main.cpp)
target_link_libraries(mcpricer PRIVATE mcpar_core)
target_compile_options(mcpricer PRIVATE ${MCPAR_WARN})

add_executable(mcrng rng_dump.cpp)
target_link_libraries(mcrng PRIVATE mcpar_core)
target_compile_options(mcrng PRIVATE ${MCPAR_WARN})

add_executable(mcserial serial.cpp)
target_link_libraries(mcserial PRIVATE mcpar_core)
target_compile_options(mcserial PRIVATE ${MCPAR_WARN})
