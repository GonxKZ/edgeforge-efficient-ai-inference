#include "edgeforge/measure.hpp"

#include <doctest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <thread>

using edgeforge::measure::run_closed;

namespace {

void nothing(std::span<std::int64_t const> /*requests*/, std::int32_t /*client*/) {}

}  // namespace

TEST_CASE("sleeping takes wall time and almost no CPU time") {
  auto const samples = run_closed({.count = 5}, [](std::span<std::int64_t const>, std::int32_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
  });
  REQUIRE(samples.size() == 5);
  for (auto const& s : samples) {
    CHECK(s.scheduled_ns <= s.started_ns);
    CHECK(s.finished_ns - s.started_ns >= 5'000'000);
    CHECK(s.thread_cpu_ns < 1'000'000);
    CHECK(s.reference_ns == 0);
  }
}

TEST_CASE("each request is answered once, whatever the number of clients") {
  for (std::int32_t const clients : {1, 4}) {
    std::array<std::atomic<int>, 200> answers{};
    auto const samples =
        run_closed({.count = 200, .clients = clients}, [&](std::span<std::int64_t const> requests, std::int32_t) {
          ++answers.at(static_cast<std::size_t>(requests.front()));
        });
    REQUIRE(samples.size() == answers.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
      CHECK(answers.at(i) == 1);
      CHECK(samples[i].request == static_cast<std::int64_t>(i));
      CHECK(samples[i].client >= 0);
      CHECK(samples[i].client < clients);
    }
  }
}

TEST_CASE("the reference loop is timed on request") {
  auto const samples = run_closed({.count = 3, .reference_loop = true}, nothing);
  for (auto const& s : samples) CHECK(s.reference_ns > 0);
}

TEST_CASE("an exception of the service stops every client and reaches the caller") {
  std::atomic<int> served{0};
  auto const service = [&](std::span<std::int64_t const> requests, std::int32_t) {
    if (requests.front() == 3) throw std::runtime_error{"broken"};
    ++served;
  };
  CHECK_THROWS_WITH_AS(static_cast<void>(run_closed({.count = 1'000'000, .clients = 4}, service)), "broken",
                       std::runtime_error);
  CHECK(served < 1'000'000 - 1);
}

TEST_CASE("a plan that makes no sense is refused") {
  CHECK(run_closed({.count = 0}, nothing).empty());
  CHECK_THROWS_AS(static_cast<void>(run_closed({.count = -1}, nothing)), std::invalid_argument);
  CHECK_THROWS_AS(static_cast<void>(run_closed({.count = 1, .clients = 0}, nothing)), std::invalid_argument);
}
