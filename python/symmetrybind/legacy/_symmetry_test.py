"""symmetry_test, a port of symmetry's symmetry_test.default.

The R function (vendor/symmetry/R/symmetry_test.R) centres the data, has
symmetry's C++ compute the statistic and its bootstrap replicates, and
turns those into a p-value. What it computes with R itself (means,
normal probabilities) is computed here by R's own routines, in _core, so
p-values match R's.
"""

import dataclasses
import math
import operator
import typing
import warnings

import numpy as np
from numpy.typing import ArrayLike

from .. import _core

# the code strings symmetry_test takes, each a function of symmetry
_STATISTICS = (
    "B1",
    "BH2",
    "BHC1",
    "BHC2",
    "BHI",
    "BHK",
    "CM",
    "FM",
    "HM",
    "K2",
    "K2U",
    "KS",
    "MGG",
    "MI",
    "MOI",
    "MOK",
    "NAC1",
    "NAC2",
    "NAI",
    "NAK",
    "RW",
    "SGN",
    "WCX",
)

# those whose R function has a parameter, k
_PARAMETRIZED = frozenset(
    ("BHC1", "BHC2", "HM", "MOI", "MOK", "NAC1", "NAC2", "NAI", "NAK")
)

_BOOT_METHODS = ("sign", "reflect")


@dataclasses.dataclass(frozen=True)
class SymmetryTestResult:
    """Result of `symmetry_test`.

    Attributes
    ----------
    stat : str
        Code string of the test statistic.
    statistic : float
        Value of the test statistic.
    pvalue : float
        p-value of the test, whose null hypothesis is that the data is
        symmetric.
    parameters : dict
        `k`, for statistics that take it, and `B`, for bootstrap tests.
    estimate : float or None
        The centre estimated from the data (its trimmed mean), for
        bootstrap tests around an unknown centre.
    """

    stat: str
    statistic: float
    pvalue: float
    parameters: typing.Dict[str, float]
    estimate: typing.Optional[float]


def _r_pow(x: float, y: float) -> float:
    """R's x^y, for the finite values used here."""
    if y == 2.0:
        return x * x
    try:
        return math.pow(x, y)
    except OverflowError:
        return math.inf


def _asymptotic_sd(stat: str, k: float) -> typing.Optional[float]:
    """Standard deviation of the normal distribution that statistic `stat`
    has asymptotically, as in symmetry's R/asymptotics.R; None if symmetry
    has no asymptotic distribution for it."""
    gamma, choose = _core._gamma, _core._choose
    sqrt_pi = math.sqrt(math.pi)
    if stat in ("CM", "MGG"):
        return 1.0
    if stat == "WCX":
        return math.sqrt(1 / 3)
    if stat == "SGN":
        return 1 / 2
    if stat == "BHI":
        return math.sqrt(1 / 20)
    if stat == "MOI":
        sigma_k = (
            _r_pow(choose(2 * k, k), 2)
            * (
                sqrt_pi * gamma(k + 1.5) * gamma(2 * k + 1)
                + 2
                * gamma(2 * k + 1.5)
                * (gamma(k + 1.5) - sqrt_pi * gamma(k + 1))
            )
            / (
                _r_pow(2, 4 * k - 1)
                * _r_pow(2 * k + 1, 2)
                * gamma(k + 1.5)
                * gamma(2 * k + 1.5)
            )
        )
        return math.sqrt(_r_pow(2 * k + 1, 2) * sigma_k)
    if stat == "NAI":
        k = k + 1
        sigma_k = (
            _r_pow(2, 3 - 2 * k)
            * (
                2 * k * (-1 + 2 * k) * sqrt_pi * gamma(k)
                + (
                    _r_pow(2, 3 + k)
                    + (-8 - _r_pow(2, 4 + k) + _r_pow(4, k)) * k
                    + 16 * _r_pow(k, 2)
                )
                * gamma(0.5 + k)
            )
        ) / (_r_pow(k, 3) * (-1 + 2 * k) * gamma(0.5 + k))
        return math.sqrt(_r_pow(k, 2) * sigma_k)
    return None


_ASYMPTOTIC = tuple(
    stat for stat in _STATISTICS if _asymptotic_sd(stat, 1.0) is not None
)


def _median(x: np.ndarray) -> float:
    """R's median(x), for a nonempty x without NaNs."""
    n = len(x)
    half = (n + 1) // 2
    ordered = np.sort(x)
    if n % 2 == 1:
        return float(ordered[half - 1])
    return _core._mean(ordered[half - 1 : half + 1])


def _mean(x: np.ndarray, trim: float) -> float:
    """R's mean(x, trim=trim)."""
    n = len(x)
    if trim > 0 and n:
        if np.isnan(x).any():
            return math.nan
        if trim >= 0.5:
            return _median(x)
        lo = math.floor(n * trim) + 1
        hi = n + 1 - lo
        x = np.sort(x)[lo - 1 : hi]
    return _core._mean(x)


def _bootstrap_pvalue(boot: np.ndarray, statistic: float) -> float:
    """R's mean(abs(boot) >= abs(statistic))."""
    if math.isnan(statistic) or np.isnan(boot).any():
        return math.nan
    return _core._mean_logical(np.abs(boot) >= abs(statistic))


def _is_fitted_model(x: typing.Any) -> bool:
    """Whether x is a fitted model rather than a sample: one with
    residuals, as from statsmodels or arch, or R's own, through rpy2."""
    try:
        r_classes = set(getattr(x, "rclass", ()))
    except TypeError:
        r_classes = set()
    return hasattr(x, "resid") or bool(r_classes & {"lm", "fGARCH"})


def symmetry_test(
    x: ArrayLike,
    stat: str,
    mu: typing.Optional[float] = None,
    bootstrap: bool = True,
    B: int = 1000,
    boot_method: str = "sign",
    trim: float = 0,
    k: float = 0,
) -> SymmetryTestResult:
    """Test whether the distribution of a sample is symmetric.

    A port of `symmetry_test` in the symmetry R package, for numeric data;
    its methods for fitted models are not yet implemented. After
    `set_seed(n)`, a bootstrap test gives the p-value that R gives after
    `set.seed(n)`.

    Parameters
    ----------
    x : array-like
        The sample, one-dimensional.
    stat : str
        Code string of the test statistic, e.g. "MOI"; one of the
        statistics in this module.
    mu : float, optional
        The centre around which to test symmetry. If not given, a bootstrap
        test estimates it, and an asymptotic test takes it to be 0.
    bootstrap : bool, default True
        Whether to compute the p-value by bootstrap, rather than from the
        asymptotic distribution of the statistic, which only some
        statistics have.
    B : int, default 1000
        The number of bootstrap replicates.
    boot_method : {"sign", "reflect"}
        How bootstrap samples are drawn from the null distribution: by
        flipping the sign of each centred observation at random, or by
        sampling with replacement from the sample and its reflection
        around the centre.
    trim : float, default 0
        The fraction of observations trimmed from each end of the sample
        when estimating the centre by a trimmed mean.
    k : float, default 0
        The parameter of the statistic, for statistics that have one.

    Returns
    -------
    SymmetryTestResult
    """
    if _is_fitted_model(x):
        raise NotImplementedError(
            "symmetry_test for fitted models, as symmetry has for lm and "
            "fGARCH models, is not yet implemented; x must be a sample"
        )
    array = np.asarray(x)
    if array.ndim != 1 or array.dtype.kind not in "biuf":
        raise TypeError("x must be a 1-D array-like of numbers")
    x = np.array(array, dtype=np.float64)  # a copy
    if boot_method not in _BOOT_METHODS:
        raise ValueError(f"boot_method must be one of {_BOOT_METHODS}")
    if stat not in _STATISTICS:
        raise ValueError(f"stat must be one of {_STATISTICS}")
    k = float(k)
    pass_k = stat in _PARAMETRIZED
    if pass_k and k == 0:
        raise ValueError(f"k must be given for stat {stat!r}")

    def statistic_of(centred: np.ndarray) -> float:
        function = getattr(_core, stat)
        return function(centred, k) if pass_k else function(centred)

    parameters = {"k": k} if pass_k else {}
    estimate = None
    if bootstrap:
        B = operator.index(B)
        if B < 0:
            raise ValueError("B must be non-negative")
        parameters["B"] = B
        if mu is None:  # unknown centre
            trim = float(trim)
            if not trim >= 0:
                raise ValueError("trim must be non-negative")
            boot = _core.boot_sample(x, trim, B, boot_method, stat, k)
            if trim != 0:
                # symmetry sorts R's x in place while estimating its
                # centre, so R computes the statistic from sorted data
                x = np.sort(x)
            estimate = _mean(x, trim)
            statistic = statistic_of(x - estimate)
        else:  # known centre
            mu = float(mu)
            boot = _core.boot_sample(x, mu, B, boot_method, stat, k, True)
            statistic = statistic_of(x - mu)
        pvalue = _bootstrap_pvalue(boot, statistic)
    else:
        sd = _asymptotic_sd(stat, k)
        if sd is None:
            raise ValueError(
                "asymptotic distributions are available only for stat in "
                f"{_ASYMPTOTIC}"
            )
        if mu is None:
            warnings.warn("mu not given; using 0", stacklevel=2)
            mu = 0.0
        statistic = statistic_of(x - float(mu))
        pvalue = 2 * (1 - _core._pnorm(abs(statistic), 0.0, sd))

    return SymmetryTestResult(
        stat=stat,
        statistic=statistic,
        pvalue=pvalue,
        parameters=parameters,
        estimate=estimate,
    )
