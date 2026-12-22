// nanobind binding wrapper
// pybind11 support has been removed - only nanobind is used

#pragma once

// Hard fail guard: detect if pybind11 was included before this header
#ifdef PYBIND11_VERSION
    #error "pybind11 headers included. pybind11 support has been removed - only nanobind is used."
#endif

#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>

namespace py = nanobind;
