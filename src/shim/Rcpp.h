// Stand-in for the parts of Rcpp that symmetry uses, so symmetry's C++
// compiles unmodified without R.
//
// symmetry uses Rcpp for arithmetic, not just containers, so the vectors
// here wrap numpy arrays. Element-wise operators, abs(), floor(), median(),
// max(), unique() and subsetting forward to numpy, which computes the same
// values as Rcpp. The rest is written out the way Rcpp does it, so results
// match R to the last bit: sum, mean, var and sd (numpy sums pairwise, and
// without long doubles), sort (numpy's can turn 0.0 into -0.0), and match
// (Rcpp's hash table, which decides what a tied or zero value matches).
//
// Everything here needs the GIL.
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// R defines this where the platform's math.h does not (e.g., MSVC)
#ifndef M_PI
#define M_PI 3.141592653589793238462643383280
#endif

namespace Rcpp {

template <int RTYPE> class Vector;

namespace symmetrybind_detail {

namespace py = pybind11;

// R type codes, as in Rinternals.h
constexpr int LGLSXP = 10;
constexpr int INTSXP = 13;
constexpr int REALSXP = 14;

template <int RTYPE> struct storage;
template <> struct storage<LGLSXP> { using type = int; };
template <> struct storage<INTSXP> { using type = int; };
template <> struct storage<REALSXP> { using type = double; };

// R's missing values: the smallest int, and a NaN with payload 1954 (here
// with the quiet bit set, as after any arithmetic, so that numpy does not
// warn of an invalid value)
constexpr int na_integer = INT_MIN;

inline double na_real() {
  const std::uint64_t bits = 0x7FF80000000007A2;
  double result;
  std::memcpy(&result, &bits, sizeof result);
  return result;
}

// R_IsNA and R_IsNaN: a NaN is either the missing value or a plain NaN
inline bool is_na_real(double x) {
  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  return std::isnan(x) && std::uint32_t(bits) == 1954;
}
inline bool is_plain_nan(double x) { return std::isnan(x) && !is_na_real(x); }

// Rcpp's traits::is_na, which counts any NaN as missing
inline bool is_na(double x) { return std::isnan(x); }
inline bool is_na(int x) { return x == na_integer; }

// numpy functions the shim forwards to; defined in src/symmetrybind.cpp
struct Numpy {
  py::object add, subtract, multiply, true_divide, negative, absolute, floor;
  py::object median, max, unique, sort;
  py::object less, less_equal, greater, greater_equal, equal, not_equal;
  py::object int32;
};
const Numpy &numpy();

// defined in src/symmetrybind.cpp
[[noreturn]] void index_error(std::ptrdiff_t i, std::ptrdiff_t size);
[[noreturn]] void shim_error(const char *message);
// raise KeyboardInterrupt etc., if a Python signal handler is pending
void check_signals();

// Rcpp's internal::NAComparator: missing values sort last, NA before NaN
template <class T> struct na_less {
  bool operator()(T left, T right) const {
    if constexpr (std::is_floating_point_v<T>) {
      const bool left_nan = left != left, right_nan = right != right;
      if (is_plain_nan(right) && is_na_real(left)) return true;
      if (left_nan != right_nan) return left_nan < right_nan;
      return left < right;
    } else {
      if (left == na_integer) return false;
      if (right == na_integer) return true;
      return left < right;
    }
  }
};

// Rcpp's sugar::IndexHash, the open-addressing table behind match(),
// reproduced so match() gives Rcpp's results: the first position of each
// value. Like Rcpp's, it hashes a looked-up value as it is, so -0.0 is only
// found by chance.
template <class T> class IndexHash {
public:
  IndexHash(const T *src, int n) : n_(n), src_(src) {
    const int desired = n * 2;
    while (m_ < desired) {
      m_ *= 2;
      ++k_;
    }
    data_.assign(std::size_t(m_), 0);
  }

  IndexHash &fill() {
    for (int i = 0; i < n_; ++i) add_value(i);
    return *this;
  }

  // 1-based position of value in the table, or NA
  int get_index(T value) const {
    std::uint32_t addr = get_addr(value);
    while (data_[addr]) {
      if (src_[data_[addr] - 1] == value) return data_[addr];
      if (++addr == std::uint32_t(m_)) addr = 0;
    }
    return na_integer;
  }

private:
  static T normalize(T value) {
    if constexpr (std::is_floating_point_v<T>) {
      if (value == 0.0) value = 0.0; // -0.0 -> 0.0
      if (is_na_real(value)) value = na_real();
      else if (std::isnan(value)) value = std::numeric_limits<T>::quiet_NaN();
    }
    return value;
  }

  std::uint32_t hash(std::uint32_t x) const {
    return (3141592653U * x) >> (32 - k_);
  }

  std::uint32_t get_addr(T value) const {
    if constexpr (std::is_floating_point_v<T>) {
      std::uint32_t words[2];
      std::memcpy(words, &value, sizeof words);
      return hash(words[0] + words[1]);
    } else {
      return hash(std::uint32_t(value));
    }
  }

  void add_value(int i) {
    const T value = normalize(src_[i]);
    std::uint32_t addr = get_addr(value);
    while (data_[addr]) {
      const T other = normalize(src_[data_[addr] - 1]);
      if (std::memcmp(&other, &value, sizeof value) == 0) return;
      if (++addr == std::uint32_t(m_)) addr = 0;
    }
    data_[addr] = i + 1;
  }

  int n_;
  int m_ = 2;
  int k_ = 1;
  const T *src_;
  std::vector<int> data_;
};

} // namespace symmetrybind_detail

// first:last, both inclusive
class Range {
public:
  Range(std::ptrdiff_t start, std::ptrdiff_t end) : start_(start), end_(end) {
    if (start > end)
      throw std::range_error("upper value must be greater than lower value");
  }
  std::ptrdiff_t get_start() const { return start_; }
  std::ptrdiff_t get_end() const { return end_; }
  std::ptrdiff_t size() const { return end_ - start_ + 1; }

private:
  std::ptrdiff_t start_;
  std::ptrdiff_t end_;
};

// A one-dimensional numpy array. As in Rcpp, copies share their data and
// clone() makes a new array; elements are reached through the array's data
// pointer, with bounds checked (Rcpp does not check, and reads whatever is
// there).
template <int RTYPE> class Vector {
public:
  using stored_type = typename symmetrybind_detail::storage<RTYPE>::type;
  using value_type = stored_type;
  using iterator = stored_type *;
  using const_iterator = const stored_type *;
  using array_type = pybind11::array_t<stored_type>;

  Vector() : Vector(0) {}

  // zero-filled, like Rcpp
  template <class N, class = std::enable_if_t<std::is_arithmetic_v<N>>>
  explicit Vector(N size) : Vector(array_type(checked_size(size))) {
    std::fill(begin(), end(), stored_type());
  }

  template <class It, class = std::enable_if_t<!std::is_arithmetic_v<It>>>
  Vector(It first, It last)
      : Vector(array_type(std::distance(first, last))) {
    std::copy(first, last, begin());
  }

  // adopt a one-dimensional, contiguous, writeable array, without copying
  explicit Vector(array_type array)
      : array_(std::move(array)), data_(array_.mutable_data()),
        size_(array_.size()) {
    if (array_.ndim() != 1 ||
        !(array_.flags() & pybind11::array::c_style))
      symmetrybind_detail::shim_error("expected a contiguous 1-D array");
  }

  std::ptrdiff_t size() const { return size_; }
  const array_type &array() const { return array_; }

  stored_type &operator[](std::ptrdiff_t i) { return data_[checked(i)]; }
  const stored_type &operator[](std::ptrdiff_t i) const {
    return data_[checked(i)];
  }

  // these copy the selected elements
  Vector operator[](const Range &range) const;
  Vector operator[](const Vector<symmetrybind_detail::LGLSXP> &mask) const;
  Vector operator[](const Vector<symmetrybind_detail::INTSXP> &index) const;
  Vector operator[](const Vector<symmetrybind_detail::REALSXP> &index) const;

  iterator begin() { return data_; }
  iterator end() { return data_ + size_; }
  const_iterator begin() const { return data_; }
  const_iterator end() const { return data_ + size_; }

  // in place; missing values go last
  Vector &sort(bool decreasing = false) {
    const symmetrybind_detail::na_less<stored_type> less;
    if (!decreasing)
      std::sort(begin(), end(), less);
    else
      std::sort(begin(), end(), [&](stored_type left, stored_type right) {
        return less(right, left);
      });
    return *this;
  }

private:
  template <class N> static pybind11::ssize_t checked_size(N size) {
    const double length = double(size);
    if (!(length >= 0 && length <= std::numeric_limits<int>::max()))
      symmetrybind_detail::shim_error("invalid vector length");
    return pybind11::ssize_t(size);
  }

  std::ptrdiff_t checked(std::ptrdiff_t i) const {
    if (std::size_t(i) >= std::size_t(size_))
      symmetrybind_detail::index_error(i, size_);
    return i;
  }

  template <class Index> Vector take(const Index &index) const;

  array_type array_;
  stored_type *data_;
  std::ptrdiff_t size_;
};

using NumericVector = Vector<symmetrybind_detail::REALSXP>;
using IntegerVector = Vector<symmetrybind_detail::INTSXP>;
using LogicalVector = Vector<symmetrybind_detail::LGLSXP>;

namespace symmetrybind_detail {

// wrap what numpy returned
template <int RTYPE> Vector<RTYPE> adopt(const py::object &result) {
  using array_type = typename Vector<RTYPE>::array_type;
  if (!py::isinstance<array_type>(result))
    shim_error("numpy returned an unexpected type");
  return Vector<RTYPE>(py::reinterpret_borrow<array_type>(result));
}

template <int RTYPE> py::object scalar(typename Vector<RTYPE>::stored_type x) {
  if constexpr (RTYPE == REALSXP) return py::float_(x);
  else return py::int_(x);
}

// lhs and rhs are arrays, or python scalars of the vector's own type
template <int RTYPE>
Vector<RTYPE> arithmetic(const py::object &ufunc, const py::object &lhs,
                         const py::object &rhs) {
  static_assert(RTYPE == REALSXP || RTYPE == INTSXP,
                "symmetrybind Rcpp shim: arithmetic on numbers only");
  if constexpr (RTYPE == REALSXP)
    return adopt<RTYPE>(ufunc(lhs, rhs));
  else // keep numpy from widening 32-bit ints
    return adopt<RTYPE>(ufunc(lhs, rhs, py::arg("dtype") = numpy().int32));
}

template <int RTYPE>
void check_same_size(const Vector<RTYPE> &lhs, const Vector<RTYPE> &rhs) {
  // Rcpp reads past the end of the shorter vector; numpy would broadcast
  if (lhs.size() != rhs.size()) shim_error("vectors differ in length");
}

// vector `op` scalar, giving R's logical values: 0, 1 or NA
template <int RTYPE>
Vector<LGLSXP> compare(const py::object &ufunc, const Vector<RTYPE> &lhs,
                       typename Vector<RTYPE>::stored_type rhs) {
  const py::object result = ufunc(lhs.array(), scalar<RTYPE>(rhs));
  if (!py::isinstance<py::array_t<bool>>(result))
    shim_error("numpy returned an unexpected type");
  const auto flags = py::reinterpret_borrow<py::array_t<bool>>(result);
  const bool *flag = flags.data();
  Vector<LGLSXP> out(lhs.size());
  const bool rhs_na = is_na(rhs);
  for (std::ptrdiff_t i = 0; i < lhs.size(); ++i)
    out[i] = rhs_na || is_na(lhs[i]) ? na_integer : int(flag[i]);
  return out;
}

} // namespace symmetrybind_detail

#define SYMMETRYBIND_ARITHMETIC(OP, UFUNC)                                    \
  template <int RTYPE>                                                        \
  Vector<RTYPE> operator OP(const Vector<RTYPE> &lhs,                         \
                            const Vector<RTYPE> &rhs) {                       \
    symmetrybind_detail::check_same_size(lhs, rhs);                           \
    return symmetrybind_detail::arithmetic<RTYPE>(                            \
        symmetrybind_detail::numpy().UFUNC, lhs.array(), rhs.array());        \
  }                                                                           \
  template <int RTYPE>                                                        \
  Vector<RTYPE> operator OP(const Vector<RTYPE> &lhs,                         \
                            typename Vector<RTYPE>::stored_type rhs) {        \
    return symmetrybind_detail::arithmetic<RTYPE>(                            \
        symmetrybind_detail::numpy().UFUNC, lhs.array(),                      \
        symmetrybind_detail::scalar<RTYPE>(rhs));                             \
  }                                                                           \
  template <int RTYPE>                                                        \
  Vector<RTYPE> operator OP(typename Vector<RTYPE>::stored_type lhs,          \
                            const Vector<RTYPE> &rhs) {                       \
    return symmetrybind_detail::arithmetic<RTYPE>(                            \
        symmetrybind_detail::numpy().UFUNC,                                   \
        symmetrybind_detail::scalar<RTYPE>(lhs), rhs.array());                \
  }

SYMMETRYBIND_ARITHMETIC(+, add)
SYMMETRYBIND_ARITHMETIC(-, subtract)
SYMMETRYBIND_ARITHMETIC(*, multiply)
#undef SYMMETRYBIND_ARITHMETIC

// R's `/` on integers gives doubles, and Rcpp's truncates; neither is used
inline NumericVector operator/(const NumericVector &lhs,
                               const NumericVector &rhs) {
  symmetrybind_detail::check_same_size(lhs, rhs);
  return symmetrybind_detail::arithmetic<symmetrybind_detail::REALSXP>(
      symmetrybind_detail::numpy().true_divide, lhs.array(), rhs.array());
}
inline NumericVector operator/(const NumericVector &lhs, double rhs) {
  return symmetrybind_detail::arithmetic<symmetrybind_detail::REALSXP>(
      symmetrybind_detail::numpy().true_divide, lhs.array(),
      pybind11::float_(rhs));
}

inline NumericVector operator-(const NumericVector &x) {
  return symmetrybind_detail::adopt<symmetrybind_detail::REALSXP>(
      symmetrybind_detail::numpy().negative(x.array()));
}

#define SYMMETRYBIND_COMPARISON(OP, UFUNC)                                    \
  template <int RTYPE>                                                        \
  LogicalVector operator OP(const Vector<RTYPE> &lhs,                         \
                            typename Vector<RTYPE>::stored_type rhs) {        \
    return symmetrybind_detail::compare(symmetrybind_detail::numpy().UFUNC,   \
                                        lhs, rhs);                            \
  }

SYMMETRYBIND_COMPARISON(<, less)
SYMMETRYBIND_COMPARISON(<=, less_equal)
SYMMETRYBIND_COMPARISON(>, greater)
SYMMETRYBIND_COMPARISON(>=, greater_equal)
SYMMETRYBIND_COMPARISON(==, equal)
SYMMETRYBIND_COMPARISON(!=, not_equal)
#undef SYMMETRYBIND_COMPARISON

inline NumericVector abs(const NumericVector &x) {
  return symmetrybind_detail::adopt<symmetrybind_detail::REALSXP>(
      symmetrybind_detail::numpy().absolute(x.array()));
}

inline NumericVector floor(const NumericVector &x) {
  return symmetrybind_detail::adopt<symmetrybind_detail::REALSXP>(
      symmetrybind_detail::numpy().floor(x.array()));
}

template <int RTYPE> Vector<RTYPE> clone(const Vector<RTYPE> &x) {
  return Vector<RTYPE>(x.begin(), x.end());
}

template <int RTYPE>
Vector<RTYPE> Vector<RTYPE>::operator[](const Range &range) const {
  if (range.get_start() < 0 || range.get_end() >= size_)
    symmetrybind_detail::index_error(
        range.get_start() < 0 ? range.get_start() : range.get_end(), size_);
  return Vector(begin() + range.get_start(), begin() + range.get_end() + 1);
}

template <int RTYPE>
Vector<RTYPE> Vector<RTYPE>::operator[](const LogicalVector &mask) const {
  namespace detail = symmetrybind_detail;
  if (mask.size() != size_)
    detail::shim_error("logical subsetting requires vectors of identical "
                       "size");
  pybind11::array_t<bool> flags(mask.size());
  bool *flag = flags.mutable_data();
  for (std::ptrdiff_t i = 0; i < mask.size(); ++i) {
    if (mask[i] == detail::na_integer)
      detail::shim_error("can't subset using a logical vector with NAs");
    flag[i] = mask[i] != 0;
  }
  return detail::adopt<RTYPE>(array_[flags]);
}

// positions are 0-based, and doubles are truncated, as in Rcpp
template <int RTYPE>
template <class Index>
Vector<RTYPE> Vector<RTYPE>::take(const Index &index) const {
  pybind11::array_t<pybind11::ssize_t> positions(index.size());
  pybind11::ssize_t *position = positions.mutable_data();
  for (std::ptrdiff_t i = 0; i < index.size(); ++i) {
    const auto value = index[i];
    // -1 < value, as truncation takes e.g. -0.5 to 0
    if (!(value > -1 && value < size_))
      symmetrybind_detail::shim_error("index error");
    position[i] = pybind11::ssize_t(value);
  }
  return symmetrybind_detail::adopt<RTYPE>(array_[positions]);
}

template <int RTYPE>
Vector<RTYPE> Vector<RTYPE>::operator[](const IntegerVector &index) const {
  return take(index);
}

template <int RTYPE>
Vector<RTYPE> Vector<RTYPE>::operator[](const NumericVector &index) const {
  return take(index);
}

// 1-based position of the first element of table equal to each element of
// x, or NA
template <int RTYPE>
IntegerVector match(const Vector<RTYPE> &x, const Vector<RTYPE> &table) {
  using T = typename Vector<RTYPE>::stored_type;
  symmetrybind_detail::IndexHash<T> hash(table.begin(), int(table.size()));
  hash.fill();
  IntegerVector result(x.size());
  for (std::ptrdiff_t i = 0; i < x.size(); ++i)
    result[i] = hash.get_index(x[i]);
  return result;
}

// distinct values, in order of first appearance, as R's unique(). Rcpp's
// come in the order of its hash table instead; symmetry sorts them
template <int RTYPE> Vector<RTYPE> unique(const Vector<RTYPE> &x) {
  namespace detail = symmetrybind_detail;
  const pybind11::tuple values_and_positions = detail::numpy().unique(
      x.array(), pybind11::arg("return_index") = true);
  const pybind11::object first_seen =
      detail::numpy().sort(values_and_positions[1]);
  return detail::adopt<RTYPE>(x.array()[first_seen]);
}

// in order, in double precision
inline double sum(const NumericVector &x) {
  double result = 0;
  for (double value : x) result += value;
  return result;
}

// two passes in long double, as R's own mean()
inline double mean(const NumericVector &x) {
  const std::ptrdiff_t n = x.size();
  long double s = std::accumulate(x.begin(), x.end(), 0.0L);
  s /= n;
  if (std::isfinite(double(s))) {
    long double t = 0.0;
    for (std::ptrdiff_t i = 0; i < n; ++i) t += x[i] - s;
    s += t / n;
  }
  return double(s);
}

inline double mean(const LogicalVector &x) {
  const std::ptrdiff_t n = x.size();
  long double s = 0.0;
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    if (x[i] == symmetrybind_detail::na_integer)
      return symmetrybind_detail::na_real();
    s += x[i];
  }
  s /= n;
  return double(s);
}

inline double var(const NumericVector &x) {
  const double average = mean(x);
  const std::ptrdiff_t n = x.size();
  double sum_squared_deviations = 0.0;
  for (std::ptrdiff_t i = 0; i != n; ++i) {
    // Rcpp writes std::pow(deviation, 2.0), which compilers turn into this
    const double deviation = x[i] - average;
    sum_squared_deviations += deviation * deviation;
  }
  return sum_squared_deviations / (n - 1);
}

inline double sd(const NumericVector &x) { return std::sqrt(var(x)); }

// like Rcpp's, numpy's median and max are NaN if any element is; they
// differ only for an empty vector, where numpy warns or raises

inline double median(const NumericVector &x) {
  if (x.size() == 0) return symmetrybind_detail::na_real();
  return symmetrybind_detail::numpy().median(x.array()).cast<double>();
}

inline double max(const NumericVector &x) {
  if (x.size() == 0) return -std::numeric_limits<double>::infinity();
  return symmetrybind_detail::numpy().max(x.array()).cast<double>();
}

} // namespace Rcpp

// R's uniform generator; defined in src/symmetrybind.cpp
extern "C" double unif_rand(void);

// R's standalone math library (vendor/r-source/src/nmath), linked in place
// of R
namespace symmetrybind_rmath {
extern "C" double choose(double n, double k);
} // namespace symmetrybind_rmath

namespace Rcpp {

// n draws from R's generator, as R's runif(n, min, max)
inline NumericVector runif(int n, double min = 0.0, double max = 1.0) {
  symmetrybind_detail::check_signals();
  NumericVector result(n);
  if (!std::isfinite(min) || !std::isfinite(max) || max < min) {
    std::fill(result.begin(), result.end(),
              std::numeric_limits<double>::quiet_NaN());
  } else if (min == max) {
    std::fill(result.begin(), result.end(), min);
  } else {
    const double diff = max - min;
    for (double &value : result) {
      double u;
      do {
        u = unif_rand();
      } while (u <= 0 || u >= 1);
      value = min + diff * u;
    }
  }
  return result;
}

} // namespace Rcpp

inline double Rf_choose(double n, double k) {
  return symmetrybind_rmath::choose(n, k);
}
