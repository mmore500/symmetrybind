# symmetrybind

[
![PyPI](https://img.shields.io/pypi/v/symmetrybind.svg)
](https://pypi.python.org/pypi/symmetrybind)
[
![Python versions](https://img.shields.io/pypi/pyversions/symmetrybind.svg)
](https://pypi.python.org/pypi/symmetrybind)
[
![CI](https://github.com/mmore500/symmetrybind/actions/workflows/ci.yaml/badge.svg)
](https://github.com/mmore500/symmetrybind/actions)
[
![License](https://img.shields.io/github/license/mmore500/symmetrybind.svg)
](https://github.com/mmore500/symmetrybind/blob/master/LICENSE)
[
![GitHub stars](https://img.shields.io/github/stars/mmore500/symmetrybind.svg?style=round-square&logo=github&label=Stars&logoColor=white)](https://github.com/mmore500/symmetrybind)

> [!WARNING]
> symmetrybind is experimental. It may produce incorrect results, and its interface is subject to change.

Python bindings for the C++ core of [symmetry](https://cran.r-project.org/package=symmetry), the R package of tests for the symmetry of a distribution around a known or unknown centre, with no R needed at build time or at runtime.

- Free software: GPL-2.0-or-later
- Repository: <https://github.com/mmore500/symmetrybind>

symmetry is by Blagoje Ivanović, Bojana Milošević and Marko Obradović, and full credit for it is due to its original authors.
symmetrybind is not an official port.

symmetrybind compiles symmetry's own C++, unmodified, and is tested against symmetry in R: its 23 test statistics agree with R's to a relative 1e-12, and seeded bootstrap p-values agree exactly.
R's random number generator is included, so `set_seed(n)` gives the same random stream as `set.seed(n)` in R.

symmetrybind is versioned independently of symmetry; `symmetrybind.symmetry_version` gives the version of symmetry it wraps.

## Usage

```python3
import numpy as np
import symmetrybind as sb

x = np.random.default_rng(1).exponential(size=50)

sb.set_seed(1)
result = sb.symmetry_test(x, "MOI", k=3)
print(result.statistic, result.pvalue)

# symmetry's C++ functions, under their own names
statistic = sb.legacy.MOI(x - result.estimate, 3)
replicates = sb.legacy.boot_sample(x, 0, 1000, "sign", "MOI", 3)
```

`symmetry_test(x, stat, mu=None, bootstrap=True, B=1000, boot_method="sign", trim=0, k=0)` is a port of symmetry's function of that name, for numeric data.
It tests the null hypothesis that `x` is symmetric around `mu`, or around an unknown centre, estimated by a trimmed mean, if `mu` is not given.
The p-value comes from `B` bootstrap replicates of the statistic or, with `bootstrap=False`, from the statistic's asymptotic distribution, where symmetry has one (`BHI`, `CM`, `MGG`, `MOI`, `NAI`, `SGN`, `WCX`).
The result has attributes `statistic`, `pvalue`, `stat`, `parameters` and `estimate` (the estimated centre).

`stat` is the code string of one of symmetry's statistics, which its [documentation](https://cran.r-project.org/web/packages/symmetry/symmetry.pdf) describes:

- `B1`, `BH2`, `BHI`, `BHK`, `CM`, `FM`, `K2`, `K2U`, `KS`, `MGG`, `MI`, `RW`, `SGN`, `WCX`, and
- `BHC1`, `BHC2`, `HM`, `MOI`, `MOK`, `NAC1`, `NAC2`, `NAI`, `NAK`, which take a parameter, `k`.

`symmetrybind.legacy` has each C++ function that symmetry exports, under its R name minus the `_Cpp` suffix: the statistics above, which take a sample that is already centred, and the resampling functions `randomize_sign`, `reflected_boot`, `boot_sample` and `mn_boot_sample`.

- Samples go in as numpy arrays or sequences of numbers, and are never modified; arrays come back as numpy arrays.
- Arguments keep their C++ names, except that the parameter of a statistic is always `k`, as in symmetry's R functions (the C++ calls it `a` for `BHC1`, `BHC2`, `HM`, `NAC1` and `NAC2`).
- Where symmetry would read outside a vector, such as `MOI` with `k=0`, an `IndexError` is raised.
- `boot_sample_lm` and `simulate_garch`, which serve symmetry's tests of the residuals of linear and GARCH models fitted in R, are not included.

## Installation

```bash
python3 -m pip install symmetrybind
```

Building from source needs a C++17 compiler and CMake:

```bash
git clone --recursive https://github.com/mmore500/symmetrybind
python3 -m pip install ./symmetrybind
```

Windows is untested, and has no wheels.

## License

symmetrybind is distributed under the GPL-2.0-or-later, as it includes the math library of R.
symmetry itself is under the MIT license; see `LICENSE-THIRD-PARTY`.

## See also

- [rpy-symmetry](https://pypi.org/project/rpy-symmetry/): bridge from R to Python of the symmetry R module using rpy2.
- [statsmodels issue #9525](https://github.com/statsmodels/statsmodels/issues/9525), on adding tests of symmetry to statsmodels.
- [castorbind](https://github.com/mmore500/castorbind), bindings of the castor R package made the same way.

## AI Use

Substantial portions of symmetrybind were prepared using agentic coding tools.

## Citing

If symmetrybind is useful in your research, please cite symmetry:

> Ivanović, B., Milošević, B., & Obradović, M. (2023). symmetry: Testing for Symmetry of Data and Model Residuals. R package version 0.2.3. <https://CRAN.R-project.org/package=symmetry>

```bibtex
@manual{ivanovic2023symmetry,
  title = {symmetry: Testing for Symmetry of Data and Model Residuals},
  author = {Ivanović, Blagoje and Milošević, Bojana and Obradović, Marko},
  year = {2023},
  note = {R package version 0.2.3},
  url = {https://CRAN.R-project.org/package=symmetry}
}
```
