// The loop says how fast a core is because its work never changes. If a compiler made it shorter, every measure that is
// divided by it would change too.
#include <valgrind/cachegrind.h>

#include "edgeforge/measure.hpp"

int main() {
  CACHEGRIND_START_INSTRUMENTATION;
  static_cast<void>(edgeforge::measure::reference_loop());
  CACHEGRIND_STOP_INSTRUMENTATION;
}
