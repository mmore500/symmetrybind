// Stand-in for RcppArmadillo. Only symmetry's boot_sample_lm uses it, which
// symmetrybind does not bind, so this is just enough for
// vendor/symmetry/src/bootstrap.cpp to compile; nothing here can be called.
#pragma once

#include <cstddef>
#include <stdexcept>

#include <Rcpp.h>

namespace arma {

[[noreturn]] inline void symmetrybind_unsupported() {
  throw std::logic_error("symmetrybind: linear algebra is not supported");
}

struct mat {};

struct colvec {
  colvec() = default;
  colvec(const double *, std::size_t, bool) {}
  const double *begin() const { symmetrybind_unsupported(); }
  const double *end() const { symmetrybind_unsupported(); }
};

inline colvec solve(const mat &, const colvec &) { symmetrybind_unsupported(); }
inline colvec operator*(const mat &, const colvec &) {
  symmetrybind_unsupported();
}
inline colvec operator-(const colvec &, const colvec &) {
  symmetrybind_unsupported();
}

} // namespace arma
