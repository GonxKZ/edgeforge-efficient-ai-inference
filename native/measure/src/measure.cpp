#include "edgeforge/measure.hpp"

#include <sched.h>
#include <sys/resource.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace edgeforge::measure {
namespace {

std::int64_t now(clockid_t clock) noexcept {
  timespec t{};
  clock_gettime(clock, &t);
  return static_cast<std::int64_t>(t.tv_sec) * 1'000'000'000 + t.tv_nsec;
}

std::int32_t preemptions() noexcept {
  rusage usage{};
  getrusage(RUSAGE_THREAD, &usage);
  return static_cast<std::int32_t>(usage.ru_nivcsw);
}

void timed(Sample& s, std::span<std::int64_t const> requests, Service const& service) {
  std::int32_t const before = preemptions();
  s.cpu_first = sched_getcpu();
  std::int64_t const thread = now(CLOCK_THREAD_CPUTIME_ID), process = now(CLOCK_PROCESS_CPUTIME_ID);
  s.started_ns = now(CLOCK_MONOTONIC);
  service(requests, s.client);
  s.finished_ns = now(CLOCK_MONOTONIC);
  s.process_cpu_ns = now(CLOCK_PROCESS_CPUTIME_ID) - process;
  s.thread_cpu_ns = now(CLOCK_THREAD_CPUTIME_ID) - thread;
  s.cpu_last = sched_getcpu();
  s.preemptions = preemptions() - before;
}

}  // namespace

std::int64_t reference_loop() noexcept {
  std::int64_t const start = now(CLOCK_THREAD_CPUTIME_ID);
  std::uint64_t x = 0x9e3779b97f4a7c15ULL;
  for (int i = 0; i < 100'000; ++i) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
  __asm__ volatile("" : : "r"(x));  // keeps the loop alive
  return now(CLOCK_THREAD_CPUTIME_ID) - start;
}

std::vector<Sample> run_closed(ClosedPlan const& plan, Service const& service) {
  if (plan.count < 0) throw std::invalid_argument{"the count of requests cannot be negative"};
  if (plan.clients < 1) throw std::invalid_argument{"there must be at least one client"};
  std::vector<Sample> samples(static_cast<std::size_t>(plan.count));
  std::atomic<std::int64_t> next{0};
  std::exception_ptr failure;
  std::mutex guard;
  auto const client = [&](std::int32_t id) {
    try {
      for (std::int64_t i = next++; i < plan.count; i = next++) {
        Sample& s = samples[static_cast<std::size_t>(i)];
        s.request = i;
        s.client = id;
        s.batch = 1;
        s.scheduled_ns = s.sent_ns = now(CLOCK_MONOTONIC);
        timed(s, {&s.request, 1}, service);
        if (plan.reference_loop) s.reference_ns = reference_loop();
      }
    } catch (...) {
      std::scoped_lock const lock{guard};
      if (!failure) failure = std::current_exception();
      next = plan.count;
    }
  };
  if (plan.clients == 1) {
    client(0);
  } else {
    std::vector<std::jthread> threads;
    threads.reserve(static_cast<std::size_t>(plan.clients));
    for (std::int32_t id = 0; id < plan.clients; ++id) threads.emplace_back(client, id);
  }
  if (failure) std::rethrow_exception(failure);
  return samples;
}

}  // namespace edgeforge::measure
