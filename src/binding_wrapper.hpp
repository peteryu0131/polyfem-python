// nanobind binding wrapper
// pybind11 support has been removed - only nanobind is used

#pragma once

// Hard fail guard: detect if pybind11 was included before this header
#ifdef PYBIND11_VERSION
    #error "pybind11 headers included. pybind11 support has been removed - only nanobind is used."
#endif

#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/ndarray.h>

namespace py = nanobind;
namespace nb = nanobind;
