#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "edgeforge/measure.hpp"

namespace py = pybind11;
using edgeforge::measure::ClosedPlan;
using edgeforge::measure::Sample;

PYBIND11_MODULE(_measure, m, py::mod_gil_not_used()) {
  m.doc() = "Stopwatch and load generator.";
  PYBIND11_NUMPY_DTYPE(Sample, request, scheduled_ns, sent_ns, started_ns, finished_ns, thread_cpu_ns, process_cpu_ns,
                       reference_ns, preemptions, cpu_first, cpu_last, client, batch, length);
  m.attr("SAMPLE") = py::dtype::of<Sample>();
  m.def("reference_loop", &edgeforge::measure::reference_loop,
        "CPU nanoseconds of a loop with a known amount of work.");
  m.def(
      "run_closed",
      [](py::function const& service, std::int64_t count, std::int32_t clients, bool reference_loop) {
        std::vector<Sample> samples;
        {
          py::gil_scoped_release const release;
          samples = run_closed(ClosedPlan{.count = count, .clients = clients, .reference_loop = reference_loop},
                               [&service](std::span<std::int64_t const> requests, std::int32_t client) {
                                 py::gil_scoped_acquire const acquire;
                                 service(requests.front(), client);
                               });
        }
        py::array_t<Sample> out(static_cast<py::ssize_t>(samples.size()));
        std::ranges::copy(samples, out.mutable_data());
        return out;
      },
      py::arg("service"), py::arg("count"), py::kw_only(), py::arg("clients") = 1, py::arg("reference_loop") = false,
      "Call service(request, client) `count` times; each client waits for its answer before the next request.");
}
