#include "symmetrybind.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// R's standalone math library (vendor/r-source/src/nmath)
extern "C" {
double gammafn(double x);
double pnorm5(double x, double mu, double sigma, int lower_tail, int log_p);
}

// numpy's C interface to its bit generators (numpy/random/bitgen.h)
struct bitgen_t {
  void *state;
  uint64_t (*next_uint64)(void *st);
  uint32_t (*next_uint32)(void *st);
  double (*next_double)(void *st);
  uint64_t (*next_raw)(void *st);
};

namespace {
// set by init_module, and never destroyed: the interpreter may be gone by
// the time static destructors run
bitgen_t *mt19937 = nullptr;
Rcpp::symmetrybind_detail::Numpy *numpy_functions = nullptr;
} // namespace

// R's unif_rand() for Mersenne-Twister (src/main/RNG.c), on numpy's
// MT19937, which is the same generator; nmath draws everything through it
extern "C" double unif_rand(void) {
  constexpr double i2_32m1 = 2.328306437080797e-10; // 1/(2^32 - 1)
  const double x = mt19937->next_uint32(mt19937->state) * 2.3283064365386963e-10;
  // as R's fixup(): never return 0 or 1
  if (x <= 0.0) return 0.5 * i2_32m1;
  if (1.0 - x <= 0.0) return 1.0 - 0.5 * i2_32m1;
  return x;
}

namespace Rcpp::symmetrybind_detail {

const Numpy &numpy() { return *numpy_functions; }

void index_error(std::ptrdiff_t i, std::ptrdiff_t size) {
  throw py::index_error("symmetrybind: index " + std::to_string(i) +
                        " is out of bounds for a vector of length " +
                        std::to_string(size));
}

void shim_error(const char *message) {
  throw py::value_error(std::string("symmetrybind: ") + message);
}

void check_signals() {
  if (PyErr_CheckSignals() != 0) throw py::error_already_set();
}

} // namespace Rcpp::symmetrybind_detail

namespace symmetrybind::_impl {

[[noreturn]] void _type_error(const char *name, const char *expected) {
  throw py::type_error(std::string("argument '") + name + "': expected " +
                       expected);
}

// a 1-D array-like of numbers or bools (which R also takes) -> doubles
py::array_t<double> _doubles_from_py(py::handle h, const char *name) {
  constexpr const char *expected = "a 1-D array-like of numbers";
  py::array a = py::array::ensure(h);
  if (!a) {
    PyErr_Clear();
    _type_error(name, expected);
  }
  if (a.ndim() != 1 || !std::strchr("biuf", a.dtype().kind()))
    _type_error(name, expected);
  auto doubles =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(a);
  if (!doubles) throw py::error_already_set();
  return doubles;
}

// R's mean() of doubles (real_mean in src/main/summary.c)
double _r_mean(const py::array_t<double> &values) {
  const double *x = values.data();
  const py::ssize_t n = values.size();
  long double s = 0.0;
  for (py::ssize_t i = 0; i < n; ++i) s += x[i];
  const bool finite_s = std::isfinite(double(s));
  if (finite_s) {
    s /= n;
  } else { // maybe just overflowed; try smaller terms
    s = 0.0;
    for (py::ssize_t i = 0; i < n; ++i) s += x[i] / n;
  }
  if (std::isfinite(double(s))) {
    long double t = 0.0;
    if (finite_s) {
      for (py::ssize_t i = 0; i < n; ++i) t += x[i] - s;
      s += t / n;
    } else {
      for (py::ssize_t i = 0; i < n; ++i) t += (x[i] - s) / n;
      s += t;
    }
  }
  return double(s);
}

template <class F> std::vector<double> _draw(long n, F &&f) {
  if (n < 0) throw py::value_error("n must be non-negative");
  std::vector<double> result(static_cast<std::size_t>(n));
  const auto lock = lock_symmetry();
  py::gil_scoped_release release;
  for (auto &x : result) x = f();
  return result;
}

} // namespace symmetrybind::_impl

namespace symmetrybind {

using namespace _impl;

std::unique_lock<std::mutex> lock_symmetry() {
  static std::mutex mutex;
  std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
  // never wait while holding the GIL, which the holder of the lock needs
  py::gil_scoped_release release;
  lock.lock();
  return lock;
}

template <> Rcpp::NumericVector from_py(py::handle h, const char *name) {
  const auto doubles = _doubles_from_py(h, name);
  return Rcpp::NumericVector(doubles.data(), doubles.data() + doubles.size());
}

void init_module(py::module_ &m) {
  const py::module_ np = py::module_::import("numpy");
  numpy_functions = new Rcpp::symmetrybind_detail::Numpy{
      np.attr("add"),           np.attr("subtract"),
      np.attr("multiply"),      np.attr("true_divide"),
      np.attr("negative"),      np.attr("absolute"),
      np.attr("floor"),         np.attr("median"),
      np.attr("max"),           np.attr("unique"),
      np.attr("sort"),          np.attr("less"),
      np.attr("less_equal"),    np.attr("greater"),
      np.attr("greater_equal"), np.attr("equal"),
      np.attr("not_equal"),     py::dtype::of<int>()};

  // R's RNG state, as numpy's MT19937 (seeded from the OS, where R would
  // use the clock); symmetrybind/_rng.py implements set.seed() etc. on it
  py::object bit_generator =
      py::module_::import("numpy.random").attr("MT19937")();
  m.attr("_bit_generator") = bit_generator;
  mt19937 = static_cast<bitgen_t *>(
      bit_generator.attr("capsule").cast<py::capsule>().get_pointer());

  m.def(
      "_with_lock",
      [](py::function f) {
        const auto lock = lock_symmetry();
        return f();
      },
      "Call f() while no symmetry function is running.");

  // R-identical draws, for testing the RNG against R itself
  m.def(
      "_runif", [](long n) { return _draw(n, unif_rand); }, py::arg("n"),
      "Same as runif(n) in R.");

  // what symmetry's R code computes with R itself, for
  // symmetrybind.symmetry_test
  m.def(
      "_mean",
      [](py::object x) { return _r_mean(_doubles_from_py(x, "x")); },
      py::arg("x"), "Same as mean(x) in R, for doubles.");
  m.def(
      "_mean_logical",
      [](py::array_t<bool, py::array::c_style> x) {
        // as logical_mean in R's src/main/summary.c
        long double s = 0.0;
        const bool *flag = x.data();
        for (py::ssize_t i = 0; i < x.size(); ++i) s += flag[i];
        return double(s / x.size());
      },
      py::arg("x").noconvert(), "Same as mean(x) in R, for a bool array.");
  m.def(
      "_pnorm",
      [](double q, double mean, double sd) {
        return pnorm5(q, mean, sd, 1, 0);
      },
      py::arg("q"), py::arg("mean") = 0.0, py::arg("sd") = 1.0,
      "Same as pnorm(q, mean, sd) in R.");
  m.def("_gamma", &gammafn, py::arg("x"), "Same as gamma(x) in R.");
  m.def("_choose", &symmetrybind_rmath::choose, py::arg("n"), py::arg("k"),
        "Same as choose(n, k) in R.");
}

} // namespace symmetrybind
