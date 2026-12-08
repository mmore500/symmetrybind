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
from symmetrybind import legacy as sbl

x = np.random.default_rng(1).exponential(size=50)

sbl.set_seed(1)
result = sbl.symmetry_test(x, "MOI", k=3)
print(result.statistic, result.pvalue)

# the statistic and its bootstrap replicates, on their own
statistic = sbl.MOI(x - result.estimate, 3)
replicates = sbl.boot_sample(x, 0, 1000, "sign", "MOI", 3)
```

`symmetrybind.legacy.symmetry_test(x, stat, mu=None, bootstrap=True, B=1000, boot_method="sign", trim=0, k=0)` is a port of symmetry's function of that name, for numeric data; its methods for `lm` and `fGARCH` models are not yet implemented.
It tests the null hypothesis that `x` is symmetric around `mu`, or around an unknown centre, estimated by a trimmed mean, if `mu` is not given.
The p-value comes from `B` bootstrap replicates of the statistic or, with `bootstrap=False`, from the statistic's asymptotic distribution, where symmetry has one (`BHI`, `CM`, `MGG`, `MOI`, `NAI`, `SGN`, `WCX`).
The result has attributes `statistic`, `pvalue`, `stat`, `parameters` and `estimate` (the estimated centre).

`stat` is the code string of one of symmetry's statistics, which its [documentation](https://cran.r-project.org/web/packages/symmetry/symmetry.pdf) describes:

- `B1`, `BH2`, `BHI`, `BHK`, `CM`, `FM`, `K2`, `K2U`, `KS`, `MGG`, `MI`, `RW`, `SGN`, `WCX`, and
- `BHC1`, `BHC2`, `HM`, `MOI`, `MOK`, `NAC1`, `NAC2`, `NAI`, `NAK`, which take a parameter, `k`.

`symmetrybind.legacy` has the test and the statistics that symmetry exports:

- `symmetry::symmetry_test` -> `symmetrybind.legacy.symmetry_test`
- `symmetry::B1` -> `symmetrybind.legacy.B1`
- `symmetry::BH2` -> `symmetrybind.legacy.BH2`
- `symmetry::BHC1` -> `symmetrybind.legacy.BHC1`
- `symmetry::BHC2` -> `symmetrybind.legacy.BHC2`
- `symmetry::BHI` -> `symmetrybind.legacy.BHI`
- `symmetry::BHK` -> `symmetrybind.legacy.BHK`
- `symmetry::CM` -> `symmetrybind.legacy.CM`
- `symmetry::FM` -> `symmetrybind.legacy.FM`
- `symmetry::HM` -> `symmetrybind.legacy.HM`
- `symmetry::K2` -> `symmetrybind.legacy.K2`
- `symmetry::K2U` -> `symmetrybind.legacy.K2U`
- `symmetry::KS` -> `symmetrybind.legacy.KS`
- `symmetry::MGG` -> `symmetrybind.legacy.MGG`
- `symmetry::MI` -> `symmetrybind.legacy.MI`
- `symmetry::MOI` -> `symmetrybind.legacy.MOI`
- `symmetry::MOK` -> `symmetrybind.legacy.MOK`
- `symmetry::NAC1` -> `symmetrybind.legacy.NAC1`
- `symmetry::NAC2` -> `symmetrybind.legacy.NAC2`
- `symmetry::NAI` -> `symmetrybind.legacy.NAI`
- `symmetry::NAK` -> `symmetrybind.legacy.NAK`
- `symmetry::RW` -> `symmetrybind.legacy.RW`
- `symmetry::SGN` -> `symmetrybind.legacy.SGN`
- `symmetry::WCX` -> `symmetrybind.legacy.WCX`

The statistics take a sample that is already centred.
`symmetrybind.legacy` also has the resampling functions that symmetry uses internally:

- `symmetry:::randomize_sign` -> `symmetrybind.legacy.randomize_sign`
- `symmetry:::reflected_boot` -> `symmetrybind.legacy.reflected_boot`
- `symmetry:::boot_sample` -> `symmetrybind.legacy.boot_sample`
- `symmetry:::mn_boot_sample` -> `symmetrybind.legacy.mn_boot_sample`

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

## AI Use

Substantial portions of symmetrybind were prepared using agentic coding tools.

## Citing

If symmetrybind is useful in your research, please cite symmetry:

> Ivanović, B., Milošević, B., & Obradović, M. (2023). symmetry: Testing for Symmetry of Data and Model Residuals. R package version 0.2.3. <https://CRAN.R-project.org/package=symmetry>

```bibtex
@manual{ivanovic2023symmetry,
  title = {symmetry: Testing for Symmetry of Data and Model Residuals},
  author = {Ivanovi{\'c}, Blagoje and Milo{\v{s}}evi{\'c}, Bojana and Obradovi{\'c}, Marko},
  year = {2023},
  note = {R package version 0.2.3},
  url = {https://CRAN.R-project.org/package=symmetry}
}
```
