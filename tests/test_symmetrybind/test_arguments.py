"""How symmetrybind.legacy takes its arguments, and what it does with bad
ones."""

import math

import numpy as np
import pytest

from symmetrybind import legacy

from ..conftest import SAMPLES, STATISTICS

X = SAMPLES["small"]


@pytest.mark.parametrize(
    "convert",
    [
        tuple,
        np.array,
        lambda x: np.array(x, dtype=np.longdouble),
        lambda x: np.repeat(x, 2)[::2],  # not contiguous
        lambda x: np.array(x)[::-1][::-1],  # negative strides
    ],
)
def test_array_likes(convert):
    assert legacy.B1(convert(X)) == legacy.B1(X)
    legacy.set_seed(2)
    expected = legacy.randomize_sign(X, 0.5)
    legacy.set_seed(2)
    np.testing.assert_array_equal(
        legacy.randomize_sign(convert(X), 0.5), expected
    )


def test_integers_and_bools_are_numbers():
    assert legacy.B1([1, 2, 4]) == legacy.B1([1.0, 2.0, 4.0])
    assert legacy.B1(np.array([1, 2, 4], dtype=np.uint8)) == legacy.B1(
        [1.0, 2.0, 4.0]
    )
    assert legacy.B1([True, False, True, True]) == legacy.B1([1, 0, 1, 1])
    assert legacy.MOI(X, 2) == legacy.MOI(X, 2.0)


def test_keyword_arguments():
    assert legacy.B1(X=X) == legacy.B1(X)
    assert legacy.MOI(k=2.0, X=X) == legacy.MOI(X, 2.0)
    # also where symmetry's C++ calls the parameter a
    assert legacy.NAC1(X=X, k=0.7) == legacy.NAC1(X, 0.7)
    with pytest.raises(TypeError):
        legacy.NAC1(X=X, a=0.7)


def test_results_are_floats_and_arrays():
    assert type(legacy.B1(X)) is float
    for result in legacy.randomize_sign(X, 0.0), legacy.boot_sample(
        X, 0.0, 4, "sign", "B1"
    ):
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64 and result.flags.writeable
    assert legacy.boot_sample(X, 0.0, 4, "sign", "B1").shape == (4,)
    assert legacy.boot_sample(X, 0.0, 0, "sign", "B1").shape == (0,)


@pytest.mark.parametrize("stat", STATISTICS)
def test_arguments_are_not_modified(stat):
    x = np.array(SAMPLES["odd"])
    original = x.copy()
    getattr(legacy, stat)(x, **STATISTICS[stat])
    # symmetry sorts its sample in place for a trimmed mean; not the
    # caller's array
    k = next(iter(STATISTICS[stat].values()), 0.0)
    legacy.boot_sample(x, 0.2, 3, "sign", stat, k)
    legacy.mn_boot_sample(x, 0.2, 3, stat, k)
    np.testing.assert_array_equal(x, original)


def test_read_only_array():
    x = np.array(X)
    x.flags.writeable = False
    assert legacy.B1(x) == legacy.B1(X)
    assert len(legacy.boot_sample(x, 0.2, 3, "sign", "B1")) == 3


@pytest.mark.parametrize(
    "x",
    [
        None,
        1.5,
        "abc",
        ["a", "b"],
        [[1.0, 2.0], [3.0, 4.0]],
        [1.0, None],
        [1 + 2j, 3.0],
        {"a": 1.0},
    ],
)
def test_bad_samples(x):
    with pytest.raises(TypeError, match="argument 'X'"):
        legacy.B1(x)
    with pytest.raises(TypeError, match="argument 'X'"):
        legacy.boot_sample(x, 0.0, 3, "sign", "B1")


def test_bad_scalars():
    with pytest.raises(TypeError, match="incompatible function arguments"):
        legacy.MOI(X, "two")
    with pytest.raises(TypeError, match="incompatible function arguments"):
        legacy.boot_sample(X, 0.0, 3.0, "sign", "B1")  # B is an int
    with pytest.raises(TypeError, match="incompatible function arguments"):
        legacy.boot_sample(X, 0.0, 3, "sign", "B1", 0.0, 1)
    with pytest.raises(TypeError, match="incompatible function arguments"):
        legacy.B1()


def test_unknown_names():
    with pytest.raises(ValueError, match="unknown stat or null_method"):
        legacy.boot_sample(X, 0.0, 3, "sign", "nope")
    with pytest.raises(ValueError, match="unknown stat or null_method"):
        legacy.boot_sample(X, 0.0, 3, "nope", "B1")
    with pytest.raises(ValueError, match="unknown stat or null_method"):
        legacy.mn_boot_sample(X, 0.0, 3, "nope")


def test_negative_count():
    with pytest.raises(ValueError, match="invalid vector length"):
        legacy.boot_sample(X, 0.0, -1, "sign", "B1")


def test_out_of_bounds_is_an_error():
    # where R reads whatever lies outside the vector
    with pytest.raises(IndexError, match="out of bounds"):
        legacy.MOI(X, 0.0)
    with pytest.raises(IndexError, match="out of bounds"):
        legacy.MI([])


def test_nan():
    # as in R, where some other statistics (e.g., KS) pass a NaN over
    x = X + [math.nan]
    for stat in "B1", "CM", "MGG", "SGN", "FM":
        assert math.isnan(getattr(legacy, stat)(x)), stat


def test_empty_sample():
    assert math.isnan(legacy.B1([]))
    assert legacy.randomize_sign([], 0.0).shape == (0,)
    with pytest.raises(ValueError):  # no values to take the mean of
        legacy.boot_sample([], 0.2, 2, "sign", "B1")
