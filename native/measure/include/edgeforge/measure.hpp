// Stopwatch and load generator. Every sample keeps the evidence needed to discard it later.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>
#include <vector>

namespace edgeforge::measure {

// Same 88 bytes as edgeforge.contracts.measurement.SAMPLE. Times come from CLOCK_MONOTONIC.
struct Sample {
  std::int64_t request{};
  std::int64_t scheduled_ns{};  // when it had to go out: latency is counted from here
  std::int64_t sent_ns{};
  std::int64_t started_ns{};
  std::int64_t finished_ns{};
  std::int64_t thread_cpu_ns{};
  std::int64_t process_cpu_ns{};
  std::int64_t reference_ns{};  // CPU time of reference_loop() right after; 0 if it was not run
  std::int32_t preemptions{};
  std::int32_t cpu_first{};
  std::int32_t cpu_last{};
  std::int32_t client{};
  std::int32_t batch{};
  std::int32_t length{};
};
static_assert(sizeof(Sample) == 88 && alignof(Sample) == 8 && std::is_trivially_copyable_v<Sample>);

// Answers the requests of one batch on the calling thread. The Python binding takes the GIL only inside it.
using Service = std::function<void(std::span<std::int64_t const> requests, std::int32_t client)>;

struct ClosedPlan {
  std::int64_t count{};
  std::int32_t clients{1};  // each one sends its next request when the previous one ends
  bool reference_loop{false};
};

// Samples come back sorted by request. An exception thrown by the service stops every client and is thrown again here.
// Throws std::invalid_argument if the count is negative or there are no clients.
[[nodiscard]] std::vector<Sample> run_closed(ClosedPlan const& plan, Service const& service);

// CPU nanoseconds of a loop with a known amount of work, under a millisecond: how fast this core is right now.
[[nodiscard]] std::int64_t reference_loop() noexcept;

}  // namespace edgeforge::measure
