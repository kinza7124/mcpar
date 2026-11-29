cmake_minimum_required(VERSION 3.20)
project(mcpar VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Normal build: -O2 (used for the reproducibility tests).
# Benchmark build: -O3 -march=native, switched on with -DMCPAR_NATIVE=ON (`make native`).
# Never -ffast-math: it reorders floating-point operations and breaks reproducibility.
option(MCPAR_NATIVE "Use -O3 -march=native (benchmarks only)" OFF)
option(MCPAR_BUILD_TESTS "Build Catch2 tests" ON)

set(CMAKE_CXX_FLAGS_RELEASE "-O2")
if(MCPAR_NATIVE)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
endif()

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(nlohmann_json 3.10 REQUIRED)   # apt: nlohmann-json3-dev

set(MCPAR_WARN -Wall -Wextra -Wpedantic)

# The compiler flags are printed in every result's "environment" block.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
set(MCPAR_FLAGS_STRING "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}")

add_subdirectory(core)   # library: RNG, statistics, payoffs, the MPI + OpenMP engine
add_subdirectory(cli)    # programs: mcpricer, mcserial, mcrng

enable_testing()
if(MCPAR_BUILD_TESTS)
  add_subdirectory(tests)
endif()
