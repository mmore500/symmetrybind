"""Compare symmetrybind with results recorded from genuine R, so it is
checked where R is unavailable; see test_reference_is_current."""

import json
import pathlib

import numpy as np
import pytest
import symmetrybind
from symmetrybind import legacy

from ..conftest import (
    RESAMPLING_CASES,
    RESAMPLING_SEED,
    SAMPLES,
    STATISTICS,
    TEST_CASES,
    TEST_SEED,
    case_id,
)

REFERENCE = json.loads(
    pathlib.Path(__file__).with_name("reference.json").read_text()
)

RTOL = 1e-12


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("stat", STATISTICS)
def test_statistic(stat, sample):
    actual = getattr(legacy, stat)(SAMPLES[sample], **STATISTICS[stat])
    expected = REFERENCE["statistics"][sample][stat]
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0.0)


@pytest.mark.parametrize(
    "name, sample, kwargs",
    RESAMPLING_CASES,
    ids=[case_id(*case) for case in RESAMPLING_CASES],
)
def test_resampling(name, sample, kwargs):
    symmetrybind.set_seed(RESAMPLING_SEED)
    actual = getattr(legacy, name)(SAMPLES[sample], **kwargs)
    expected = REFERENCE["resampling"][case_id(name, sample, kwargs)]
    assert isinstance(actual, np.ndarray) and actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0.0)


@pytest.mark.parametrize(
    "sample, kwargs",
    TEST_CASES,
    ids=[case_id(*case) for case in TEST_CASES],
)
def test_symmetry_test(sample, kwargs):
    symmetrybind.set_seed(TEST_SEED)
    result = symmetrybind.symmetry_test(SAMPLES[sample], **kwargs)
    statistic, pvalue = REFERENCE["tests"][case_id(sample, kwargs)]
    np.testing.assert_allclose(
        result.statistic, statistic, rtol=RTOL, atol=0.0
    )
    assert result.pvalue == pvalue
