find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
  include(FetchContent)
  FetchContent_Declare(Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git GIT_TAG v3.4.0)
  FetchContent_MakeAvailable(Catch2)
endif()

add_executable(test_numerics test_numerics.cpp)
target_link_libraries(test_numerics PRIVATE mcpar_core Catch2::Catch2WithMain)
target_compile_options(test_numerics PRIVATE ${MCPAR_WARN})

add_executable(test_engine test_engine.cpp catch_mpi_main.cpp)
target_link_libraries(test_engine PRIVATE mcpar_core Catch2::Catch2)
target_compile_options(test_engine PRIVATE ${MCPAR_WARN})

add_test(NAME unit_numerics COMMAND test_numerics)
add_test(NAME unit_engine COMMAND test_engine)
set_tests_properties(unit_numerics unit_engine PROPERTIES LABELS unit)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME mpi_integration
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/mpi_integration.py
                 $<TARGET_FILE:mcpricer> ${MPIEXEC_EXECUTABLE})
set_tests_properties(mpi_integration PROPERTIES LABELS mpi TIMEOUT 900)
