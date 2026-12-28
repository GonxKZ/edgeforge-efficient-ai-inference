# doctest is one header: with Catch2, 117 of the 119 steps of the build were of Catch2.
include(FetchContent)
FetchContent_Declare(doctest URL https://github.com/doctest/doctest/archive/refs/tags/v2.5.3.tar.gz
                     URL_HASH SHA256=174ebc4e769928959614789c5b4e9c3d0a0f81a62bb608756b127bfebfb21331 SOURCE_SUBDIR none)
FetchContent_MakeAvailable(doctest)
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/doctest_main.cpp"
     CONTENT "#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN\n#include <doctest.h>\n" @ONLY)
add_library(edgeforge_doctest STATIC "${CMAKE_BINARY_DIR}/doctest_main.cpp")
target_include_directories(edgeforge_doctest SYSTEM PUBLIC "${doctest_SOURCE_DIR}/doctest")
include("${doctest_SOURCE_DIR}/scripts/cmake/doctest.cmake")
