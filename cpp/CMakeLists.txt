cmake_minimum_required(VERSION 3.21)
project(radio_free_free LANGUAGES CXX)

find_package(Kokkos CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
  RESULT_VARIABLE RFF_PYTHON_NUMPY_RESULT
  OUTPUT_QUIET
  ERROR_QUIET
)
if(NOT RFF_PYTHON_NUMPY_RESULT EQUAL 0)
  message(FATAL_ERROR
    "The selected Python interpreter (${Python3_EXECUTABLE}) must be able to import NumPy. "
    "Configure with -DPython3_EXECUTABLE=/path/to/python3.")
endif()

add_executable(rff-transfer src/main.cpp)
target_compile_features(rff-transfer PRIVATE cxx_std_17)
target_link_libraries(rff-transfer PRIVATE Kokkos::kokkos Python3::Python)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(rff-transfer PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(RFF_BUILD_TESTS "Build C++ regression tests" OFF)
if(RFF_BUILD_TESTS)
  enable_testing()
  add_executable(rff-cache-tests tests/operator_cache.cpp)
  target_compile_features(rff-cache-tests PRIVATE cxx_std_17)
  target_link_libraries(rff-cache-tests PRIVATE Kokkos::kokkos Python3::Python)
  add_test(NAME operator-cache COMMAND rff-cache-tests)
  add_test(NAME operator-cache-partitions COMMAND rff-cache-tests
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache-model.ini" --expect-fallback)
  set_tests_properties(operator-cache-partitions PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=1")
  add_executable(rff-transverse-tests tests/transverse_quadtree.cpp)
  target_compile_features(rff-transverse-tests PRIVATE cxx_std_17)
  add_test(NAME transverse-quadtree COMMAND rff-transverse-tests)
endif()
