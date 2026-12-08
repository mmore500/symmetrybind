"""Compare symmetrybind with symmetry itself, called from genuine R."""

import json
import os
import pathlib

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
    assert_matches_r,
    case_id,
    check,
    parameter,
    to_r_args,
    to_r_call,
    to_r_literal,
)

REFERENCE = pathlib.Path(__file__).with_name("reference.json")

# statistics agree with R to within this, and usually to the last bit
RTOL = 1e-12


def test_copies_share_data_as_in_rcpp(r):
    # Rcpp vectors share data when copied, so symmetry sorts R's own x in
    # place when it estimates a trimmed mean...
    x = [3.0, 1.0, 2.0, 5.0, 4.0]
    after = r.eval(
        f"x <- {to_r_literal(x)}\n"
        'b <- symmetry:::boot_sample(x, 0.2, 3, "sign", "B1")\n'
        "x"
    )
    assert after == sorted(x)
    # ...and resamples the sorted values; the shim's vectors do the same
    kwargs = dict(mu_param=0.2, B=3, null_method="sign", stat="B1")
    check(r, "boot_sample", seed=1, X=x, **kwargs)
    symmetrybind.set_seed(1)
    from_sorted = legacy.boot_sample(X=sorted(x), **kwargs)
    symmetrybind.set_seed(1)
    assert legacy.boot_sample(X=x, **kwargs).tolist() == from_sorted.tolist()


def test_clone_copies_as_in_rcpp(r):
    # BH2 sorts a clone of its input, then looks the sorted values up in
    # the input, so it is wrong unless clone() copies
    check(r, "BH2", X=[3.0, -1.0, 2.0, -5.0, 4.0])


@pytest.mark.parametrize("sample", SAMPLES)
def test_statistics(r, sample):
    x = SAMPLES[sample]
    expected = _r_statistics(r, x)
    for stat, kwargs in STATISTICS.items():
        actual = getattr(legacy, stat)(X=x, **kwargs)
        assert_matches_r(actual, expected[stat], rtol=RTOL)


@pytest.mark.parametrize("sample", ["nan", "one"])
def test_statistics_of_degenerate_samples(r, sample):
    x = {"nan": [0.3, float("nan"), -1.2, 2.5, 0.1], "one": [0.7]}[sample]
    # with a NaN, R itself crashes in BH2 and RW, and raises in MI
    crashes = ("BH2", "MI", "RW") if sample == "nan" else ()
    for stat, kwargs in STATISTICS.items():
        if stat in crashes:
            with pytest.raises((IndexError, ValueError)):
                getattr(legacy, stat)(X=x, **kwargs)
        else:
            check(r, stat, rtol=RTOL, X=x, **kwargs)


@pytest.mark.parametrize("name", ["randomize_sign", "reflected_boot"])
@pytest.mark.parametrize("mu", [0.0, 0.4])
def test_null_samples(r, name, mu):
    for sample in SAMPLES.values():
        check(r, name, seed=5, X=sample, mu=mu)


@pytest.mark.parametrize("stat", STATISTICS)
@pytest.mark.parametrize("sample", ["odd", "ties"])
def test_boot_sample(r, stat, sample):
    for null_method in "sign", "reflect":
        for mu_param, known_mean in (0.0, False), (0.2, False), (0.3, True):
            check(
                r,
                "boot_sample",
                seed=11,
                rtol=RTOL,
                X=SAMPLES[sample],
                mu_param=mu_param,
                B=25,
                null_method=null_method,
                stat=stat,
                k=parameter(stat),
                known_mean=known_mean,
            )


@pytest.mark.parametrize("stat", STATISTICS)
def test_mn_boot_sample(r, stat):
    for mu_param, known_mean in (0.0, False), (0.25, False), (1.5, True):
        check(
            r,
            "mn_boot_sample",
            seed=13,
            rtol=RTOL,
            X=SAMPLES["even"],
            mu_param=mu_param,
            B=12,
            stat=stat,
            k=parameter(stat),
            known_mean=known_mean,
        )


def test_mn_boot_sample_defaults(r):
    kwargs = dict(X=SAMPLES["odd"], mu_param=0.0, B=8, stat="B1")
    check(r, "mn_boot_sample", seed=2, rtol=RTOL, **kwargs)
    check(r, "mn_boot_sample", seed=2, rtol=RTOL, q=0.75, **kwargs)


def _r_symmetry_test(x, kwargs):
    # R names the result's parts differently, and omits the estimate when
    # the centre is known
    return (
        f"{{set.seed({TEST_SEED})\n"
        f"t <- symmetry_test({to_r_args({'x': x, **kwargs})})\n"
        "c(t$statistic, t$p.value, "
        "if (is.null(t$estimate)) NaN else t$estimate)}"
    )


def _symmetry_test(x, kwargs):
    symmetrybind.set_seed(TEST_SEED)
    result = symmetrybind.symmetry_test(x, **kwargs)
    estimate = float("nan") if result.estimate is None else result.estimate
    return result.statistic, result.pvalue, estimate


@pytest.mark.parametrize("stat", STATISTICS)
@pytest.mark.parametrize("sample", ["even", "small", "zeros"])
def test_bootstrap_test(r, stat, sample):
    x = SAMPLES[sample]
    cases = [
        dict(
            stat=stat,
            mu=mu,
            B=150,
            boot_method=boot_method,
            trim=trim,
            k=parameter(stat),
        )
        for boot_method in ("sign", "reflect")
        for mu, trim in ((None, 0.0), (None, 0.2), (None, 0.5), (0.3, 0.0))
    ]
    calls = ", ".join(_r_symmetry_test(x, kwargs) for kwargs in cases)
    for kwargs, expected in zip(cases, r.eval(f"list({calls})")):
        statistic, pvalue, estimate = _symmetry_test(x, kwargs)
        assert_matches_r(statistic, expected[0], rtol=RTOL)
        assert_matches_r(pvalue, expected[1])  # exactly
        assert_matches_r(estimate, expected[2], rtol=RTOL)


@pytest.mark.parametrize(
    "stat, k",
    [
        ("BHI", 0),
        ("CM", 0),
        ("MGG", 0),
        ("MOI", 1),
        ("MOI", 3),
        ("NAI", 2),
        ("NAI", 5),
        ("SGN", 0),
        ("WCX", 0),
    ],
)
def test_asymptotic_test(r, stat, k):
    for x in SAMPLES.values():
        for mu in 0.0, 0.25:
            kwargs = dict(stat=stat, mu=mu, bootstrap=False, k=k)
            (expected,) = r.eval(f"list({_r_symmetry_test(x, kwargs)})")
            statistic, pvalue, _ = _symmetry_test(x, kwargs)
            assert_matches_r(statistic, expected[0], rtol=RTOL)
            assert_matches_r(pvalue, expected[1], rtol=RTOL)


def _r_statistics(r, x):
    """Every statistic of a sample, from one run of R."""
    calls = (
        f"{stat}={to_r_call(stat, {'X': x, **kwargs})}"
        for stat, kwargs in STATISTICS.items()
    )
    return r.eval(f"list({', '.join(calls)})")


def _reference_from_r(r):
    """What tests/test_symmetrybind/reference.json records, from R."""
    statistics = {
        sample: {stat: value[0] for stat, value in _r_statistics(r, x).items()}
        for sample, x in SAMPLES.items()
    }
    calls = ", ".join(
        f"{{set.seed({RESAMPLING_SEED})\n"
        f"{to_r_call(name, {'X': SAMPLES[sample], **kwargs})}}}"
        for name, sample, kwargs in RESAMPLING_CASES
    )
    resampling = {
        case_id(*case): result
        for case, result in zip(RESAMPLING_CASES, r.eval(f"list({calls})"))
    }
    calls = ", ".join(
        _r_symmetry_test(SAMPLES[sample], kwargs)
        for sample, kwargs in TEST_CASES
    )
    tests = {
        case_id(sample, kwargs): result[:2]  # statistic, p-value
        for (sample, kwargs), result in zip(
            TEST_CASES, r.eval(f"list({calls})")
        )
    }
    return {"statistics": statistics, "resampling": resampling, "tests": tests}


def test_reference_is_current(r):
    """reference.json holds what R gives; test_reference.py compares
    symmetrybind with it where R is unavailable. To rewrite it from R, run
    this test with $SYMMETRYBIND_UPDATE_REFERENCE set."""
    reference = _reference_from_r(r)
    if os.environ.get("SYMMETRYBIND_UPDATE_REFERENCE"):
        REFERENCE.write_text(json.dumps(reference, indent=1) + "\n")
    stored = json.loads(REFERENCE.read_text())
    assert stored.keys() == reference.keys()
    for part in reference:
        assert stored[part].keys() == reference[part].keys()
        for key, expected in reference[part].items():
            if isinstance(expected, dict):
                assert stored[part][key].keys() == expected.keys()
                for stat in expected:
                    assert_matches_r(
                        stored[part][key][stat], expected[stat], rtol=RTOL
                    )
            else:
                assert_matches_r(stored[part][key], expected, rtol=RTOL)
