"""Compare symmetrybind with symmetry itself, called from genuine R."""

import pytest

from symmetrybind import legacy

from ..conftest import (
    SAMPLES,
    STATISTICS,
    assert_matches_r,
    check,
    parameter,
    to_r_args,
    to_r_call,
    to_r_literal,
)

# the seed of each test of symmetry
TEST_SEED = 7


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
    legacy.set_seed(1)
    from_sorted = legacy.boot_sample(X=sorted(x), **kwargs)
    legacy.set_seed(1)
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
        assert_matches_r(actual, expected[stat], exact=False)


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
            check(r, stat, exact=False, X=x, **kwargs)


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
                exact=False,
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
            exact=False,
            X=SAMPLES["even"],
            mu_param=mu_param,
            B=12,
            stat=stat,
            k=parameter(stat),
            known_mean=known_mean,
        )


def test_mn_boot_sample_defaults(r):
    kwargs = dict(X=SAMPLES["odd"], mu_param=0.0, B=8, stat="B1")
    check(r, "mn_boot_sample", seed=2, exact=False, **kwargs)
    check(r, "mn_boot_sample", seed=2, exact=False, q=0.75, **kwargs)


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
    legacy.set_seed(TEST_SEED)
    result = legacy.symmetry_test(x, **kwargs)
    estimate = float("nan") if result.estimate is None else result.estimate
    return result.statistic, result.pvalue, estimate


@pytest.mark.parametrize("stat", STATISTICS)
@pytest.mark.parametrize("sample", ["odd", "even", "small", "zeros"])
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
        assert_matches_r(statistic, expected[0], exact=False)
        assert_matches_r(pvalue, expected[1])  # exactly
        assert_matches_r(estimate, expected[2], exact=False)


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
            assert_matches_r(statistic, expected[0], exact=False)
            assert_matches_r(pvalue, expected[1], exact=False)


def _r_statistics(r, x):
    """Every statistic of a sample, from one run of R."""
    calls = (
        f"{stat}={to_r_call(stat, {'X': x, **kwargs})}"
        for stat, kwargs in STATISTICS.items()
    )
    return r.eval(f"list({', '.join(calls)})")
