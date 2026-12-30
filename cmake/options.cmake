# Warnings and sanitizers that every native target takes with edgeforge_options(<target>). The warnings become errors
# with CMAKE_COMPILE_WARNING_AS_ERROR, as the Makefile and the CI do: a newer compiler must not stop an installation.
function(edgeforge_options target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
                                           -Wnon-virtual-dtor -Wold-style-cast -Wcast-align)
  if(EDGEFORGE_SANITIZE)
    target_compile_options(${target} PRIVATE -fsanitize=${EDGEFORGE_SANITIZE} -fno-omit-frame-pointer
                                             -fno-sanitize-recover=all)
    target_link_options(${target} PUBLIC -fsanitize=${EDGEFORGE_SANITIZE})
  endif()
endfunction()
