// Conversions between Python and the Rcpp shim, used by the generated
// bindings (_core.cpp, written by src/gen_bindings.py).
#pragma once

#include <functional>
#include <mutex>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Rcpp.h>

namespace symmetrybind {

namespace py = pybind11;

// R's RNG keeps global state, so calls into symmetry are serialized; this
// waits for the lock without holding the GIL
std::unique_lock<std::mutex> lock_symmetry();

// convert a Python array or list argument to the vector a symmetry function
// takes (pybind11 converts scalar and string arguments itself). The vector
// is a copy: symmetry sorts some of its inputs in place
template <class T> T from_py(py::handle h, const char *name);
template <> Rcpp::NumericVector from_py(py::handle h, const char *name);

inline py::object to_py(double x) { return py::float_(x); }
inline py::object to_py(const Rcpp::NumericVector &x) { return x.array(); }

// run a symmetry function, then convert its result. The GIL stays held, as
// the shim's vectors are numpy arrays
template <class F> py::object call(F &&f) {
  const auto lock = lock_symmetry();
  try {
    return to_py(f());
  } catch (const std::bad_function_call &) {
    // symmetry looks statistics and resampling methods up by name, and
    // calls whatever it found
    throw py::value_error("unknown stat or null_method");
  }
}

// RNG functions, symmetry_version etc.
void init_module(py::module_ &m);

} // namespace symmetrybind
