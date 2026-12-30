# Runs PROGRAM under Cachegrind and compares the instructions of its measured part with EXPECTED.
execute_process(COMMAND "${VALGRIND}" --tool=cachegrind --cache-sim=no --instr-at-start=no
                        --cachegrind-out-file=/dev/null "${PROGRAM}"
                RESULT_VARIABLE status ERROR_VARIABLE log OUTPUT_QUIET)
if(NOT status EQUAL 0 OR NOT log MATCHES "I +refs: +([0-9,]+)")
  message(FATAL_ERROR "Cachegrind did not count anything (exit ${status}):\n${log}")
endif()
string(REPLACE "," "" counted "${CMAKE_MATCH_1}")
message(STATUS "${counted} instructions, ${EXPECTED} expected")
math(EXPR limit "${EXPECTED} + ${EXPECTED} / 100")
if(counted EQUAL 0)
  message(FATAL_ERROR "the program never started the instrumentation")
elseif(counted GREATER limit)
  message(FATAL_ERROR "that is over 1 % more: make it cheaper, or explain the new number where the test is declared")
endif()
