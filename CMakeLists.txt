cmake_minimum_required(VERSION 3.20)
project(mcpar VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Reproducibility tests use -O2 without -march=native (spec section 4).
# Benchmarks may opt in to -O3 -march=native with MCPAR_NATIVE=ON.
option(MCPAR_NATIVE "Use -O3 -march=native (benchmarks only)" OFF)
option(MCPAR_BUILD_TESTS "Build Catch2 tests" ON)
set(MCPAR_SANITIZE "" CACHE STRING "Sanitizers, e.g. address,undefined")

set(CMAKE_CXX_FLAGS_RELEASE "-O2")
if(MCPAR_NATIVE)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
endif()
# Never -ffast-math: it breaks reproducibility.

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)

find_package(nlohmann_json 3.10 QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
  FetchContent_MakeAvailable(json)
endif()

set(MCPAR_WARN -Wall -Wextra -Wpedantic)

string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
set(MCPAR_FLAGS_STRING "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}")
if(MCPAR_SANITIZE)
  set(MCPAR_FLAGS_STRING "${MCPAR_FLAGS_STRING} -fsanitize=${MCPAR_SANITIZE}")
  add_compile_options(-fsanitize=${MCPAR_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${MCPAR_SANITIZE})
endif()

foreach(_d core cli)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_d}/CMakeLists.txt)
    add_subdirectory(${_d})
  endif()
endforeach()

add_executable(hello cli/hello.cpp)
target_link_libraries(hello PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)
target_compile_options(hello PRIVATE ${MCPAR_WARN})

enable_testing()
add_test(NAME hello_mpi COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 --bind-to none $<TARGET_FILE:hello>)
if(MCPAR_BUILD_TESTS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt)
  add_subdirectory(tests)
endif()
