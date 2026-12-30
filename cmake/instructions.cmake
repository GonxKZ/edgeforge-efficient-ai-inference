# edgeforge_count_instructions(<target> <expected>) adds a test with the label `instructions`. Cachegrind counts what
# <target> executes between CACHEGRIND_START_INSTRUMENTATION and CACHEGRIND_STOP_INSTRUMENTATION, and the test fails if
# that is over 1 % more than <expected>. Unlike a time, the count is the same on a busy machine.
#
# Every compiler gives another number: the expected ones are those of GCC with optimization, and there is no test for
# the others. Without Valgrind there is no test either, and CMake says so.
find_program(EDGEFORGE_VALGRIND valgrind)

function(edgeforge_count_instructions target expected)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR EDGEFORGE_SANITIZE)
    return()
  endif()
  if(NOT EDGEFORGE_VALGRIND)
    message(STATUS "Valgrind is not installed: ${target} is not a test here")
    return()
  endif()
  add_test(NAME "${target}"
           COMMAND "${CMAKE_COMMAND}" "-DVALGRIND=${EDGEFORGE_VALGRIND}" "-DPROGRAM=$<TARGET_FILE:${target}>"
                   "-DEXPECTED=${expected}" -P "${PROJECT_SOURCE_DIR}/cmake/count_instructions.cmake")
  set_tests_properties("${target}" PROPERTIES LABELS instructions)
endfunction()
