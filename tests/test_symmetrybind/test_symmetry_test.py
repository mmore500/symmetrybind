"""symmetrybind.legacy.symmetry_test, without R; test_against_r.py compares its
results with R's."""

import dataclasses
import math
import warnings

import numpy as np
import pytest

from symmetrybind import legacy
from symmetrybind.legacy import symmetry_test

from ..conftest import SAMPLES, STATISTICS, parameter

X = SAMPLES["odd"]


def test_result():
    legacy.set_seed(1)
    result = symmetry_test(X, "MOI", k=2)
    assert isinstance(result, legacy.SymmetryTestResult)
    assert result.stat == "MOI"
    assert type(result.statistic) is float and type(result.pvalue) is float
    assert 0 <= result.pvalue <= 1
    assert result.parameters == {"k": 2.0, "B": 1000}
    assert result.estimate == pytest.approx(np.mean(X))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.pvalue = 0.5


@pytest.mark.parametrize("stat", STATISTICS)
def test_every_statistic(stat):
    k = parameter(stat)
    legacy.set_seed(3)
    result = symmetry_test(X, stat, B=50, k=k)
    # the statistic of the centred sample, and the share of replicates at
    # least as extreme
    centred = np.array(X) - result.estimate
    assert result.statistic == getattr(legacy, stat)(
        centred, **STATISTICS[stat]
    )
    legacy.set_seed(3)
    boot = legacy.boot_sample(X, 0.0, 50, "sign", stat, k)
    assert result.pvalue == np.mean(np.abs(boot) >= abs(result.statistic))
    assert result.parameters == ({"k": k} if k else {}) | {"B": 50}


def test_seed_makes_it_reproducible():
    legacy.set_seed(8)
    first = symmetry_test(X, "B1")
    assert symmetry_test(X, "B1") != first
    legacy.set_seed(8)
    assert symmetry_test(X, "B1") == first


def test_known_centre():
    legacy.set_seed(5)
    result = symmetry_test(X, "B1", mu=0.5, B=40)
    assert result.estimate is None
    assert result.statistic == legacy.B1(np.array(X) - 0.5)
    legacy.set_seed(5)
    boot = legacy.boot_sample(X, 0.5, 40, "sign", "B1", 0.0, True)
    assert result.pvalue == np.mean(np.abs(boot) >= abs(result.statistic))


@pytest.mark.parametrize("trim", [0.1, 0.25, 0.5, 0.9])
def test_trimmed_centre(trim):
    result = symmetry_test(X, "B1", B=10, trim=trim)
    ordered = np.sort(X)
    cut = min(math.floor(len(X) * trim), (len(X) - 1) // 2)
    expected = np.mean(ordered[cut : len(X) - cut])
    assert result.estimate == pytest.approx(expected)
    assert result.statistic == legacy.B1(ordered - result.estimate)


def test_reflect_method():
    legacy.set_seed(6)
    result = symmetry_test(X, "CM", B=30, boot_method="reflect")
    legacy.set_seed(6)
    boot = legacy.boot_sample(X, 0.0, 30, "reflect", "CM")
    assert result.pvalue == np.mean(np.abs(boot) >= abs(result.statistic))


def test_asymptotic():
    result = symmetry_test(X, "SGN", mu=0.0, bootstrap=False)
    assert result.statistic == legacy.SGN(X)
    # the sign statistic is asymptotically normal with sd 1/2
    expected = math.erfc(abs(result.statistic) / 0.5 / math.sqrt(2))
    assert result.pvalue == pytest.approx(expected, rel=1e-12)
    assert result.parameters == {} and result.estimate is None
    result = symmetry_test(X, "MOI", mu=0.2, bootstrap=False, k=2)
    assert result.parameters == {"k": 2.0}
    assert 0 < result.pvalue < 1


def test_asymptotic_without_centre_warns():
    with pytest.warns(UserWarning, match="mu not given"):
        result = symmetry_test(X, "CM", bootstrap=False)
    assert result == symmetry_test(X, "CM", mu=0, bootstrap=False)


def test_asymptotic_unavailable():
    with pytest.raises(ValueError, match="asymptotic"):
        symmetry_test(X, "B1", mu=0, bootstrap=False)


def test_draws_nothing_when_asymptotic():
    legacy.set_seed(2)
    state = legacy.get_rng_state()
    symmetry_test(X, "CM", mu=0, bootstrap=False)
    assert legacy.get_rng_state() == state


def test_sample_is_not_modified():
    x = np.array(X)
    symmetry_test(x, "B1", B=5, trim=0.2)
    np.testing.assert_array_equal(x, X)


def test_array_likes():
    legacy.set_seed(1)
    expected = symmetry_test([1.0, 2.0, 4.0, 8.0, 5.0], "B1", B=20)
    for x in (1, 2, 4, 8, 5), np.array([1, 2, 4, 8, 5], dtype=np.int16):
        legacy.set_seed(1)
        assert symmetry_test(x, "B1", B=20) == expected


def test_nan():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = symmetry_test(X + [math.nan], "B1", B=5)
    assert math.isnan(result.statistic) and math.isnan(result.pvalue)


def test_no_replicates():
    assert math.isnan(symmetry_test(X, "B1", B=0).pvalue)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        (dict(stat="nope"), ValueError, "stat must be one of"),
        (dict(stat="boot_sample"), ValueError, "stat must be one of"),
        (dict(stat="MOI"), ValueError, "k must be given"),
        (dict(stat="B1", boot_method="nope"), ValueError, "boot_method"),
        (dict(stat="B1", B=-1), ValueError, "B must be non-negative"),
        (dict(stat="B1", B=10.0), TypeError, "integer"),
        (dict(stat="B1", trim=-0.1), ValueError, "trim"),
        (dict(stat="B1", trim=math.nan), ValueError, "trim"),
    ],
)
def test_bad_arguments(kwargs, error, match):
    with pytest.raises(error, match=match):
        symmetry_test(X, **kwargs)


@pytest.mark.parametrize("x", [None, 1.5, "abc", ["a"], [[1.0], [2.0]]])
def test_bad_samples(x):
    with pytest.raises(TypeError, match="x must be"):
        symmetry_test(x, "B1")


class _Model:
    """Stands in for a fitted model, e.g. of statsmodels."""

    resid = np.array(X)


class _RModel:
    """Stands in for a model fitted in R, through rpy2."""

    rclass = ("lm",)


@pytest.mark.parametrize("model", [_Model(), _RModel()])
def test_fitted_models_are_not_implemented(model):
    with pytest.raises(NotImplementedError, match="not yet implemented"):
        symmetry_test(model, "B1")
