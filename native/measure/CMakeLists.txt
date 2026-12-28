add_library(edgeforge_measure STATIC src/measure.cpp)
target_include_directories(edgeforge_measure PUBLIC include)
edgeforge_options(edgeforge_measure)

if(EDGEFORGE_PYTHON)
  pybind11_add_module(_measure MODULE src/module.cpp)
  target_link_libraries(_measure PRIVATE edgeforge_measure)
  edgeforge_options(_measure)
  install(TARGETS _measure LIBRARY DESTINATION edgeforge)
endif()

if(EDGEFORGE_TESTS)
  add_executable(measure_test tests/measure_test.cpp)
  target_link_libraries(measure_test PRIVATE edgeforge_measure edgeforge_doctest)
  edgeforge_options(measure_test)
  doctest_discover_tests(measure_test)

  if(EDGEFORGE_VALGRIND)
    add_executable(reference_loop_instructions tests/reference_loop_instructions.cpp)
    target_link_libraries(reference_loop_instructions PRIVATE edgeforge_measure)
    # 100,000 rounds of four instructions, and reading the clock twice
    edgeforge_count_instructions(reference_loop_instructions 400200)
  endif()
endif()
