"""Run genuine R and symmetry on the fly, for comparison with symmetrybind.

R is found from $SYMMETRYBIND_RSCRIPT, else Rscript on the PATH (see
tests/install_r_env.py). Tests that need R are skipped when it, or the
matching symmetry version, is unavailable, unless $SYMMETRYBIND_REQUIRE_R
is set, in which case they fail.
"""

import json
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
import typing

import numpy as np
import pytest

import symmetrybind

# serialize R values as JSON with jsonlite: 17 significant digits round-trip
# doubles exactly, and NaN/NA and infinities become the tokens python's json
# accepts
R_PRELUDE = r"""
suppressPackageStartupMessages({library(symmetry); library(jsonlite)})
.tojson <- function(x) {
  json <- toJSON(x, digits = I(17), na = "string", null = "null")
  json <- gsub('"(NaN|NA)"', "NaN", json)
  json <- gsub('"-Inf"', "-Infinity", json)
  gsub('"Inf"', "Infinity", json)
}
"""

# symmetry's C++ functions that keep their name in symmetrybind.legacy; the
# others, the statistics, lose a _Cpp suffix
RESAMPLERS = (
    "randomize_sign",
    "reflected_boot",
    "boot_sample",
    "mn_boot_sample",
)

# statistic -> arguments besides the sample
STATISTICS = {
    "B1": {},
    "BH2": {},
    "BHC1": {"k": 0.7},
    "BHC2": {"k": 0.7},
    "BHI": {},
    "BHK": {},
    "CM": {},
    "FM": {},
    "HM": {"k": 0.7},
    "K2": {},
    "K2U": {},
    "KS": {},
    "MGG": {},
    "MI": {},
    "MOI": {"k": 2.0},
    "MOK": {"k": 2.0},
    "NAC1": {"k": 0.7},
    "NAC2": {"k": 0.7},
    "NAI": {"k": 3.0},
    "NAK": {"k": 3.0},
    "RW": {},
    "SGN": {},
    "WCX": {},
}


def parameter(stat: str) -> float:
    """A value for the parameter of a statistic, or 0 if it has none."""
    return next(iter(STATISTICS[stat].values()), 0.0)


# fixed inputs: odd and even n, n < 10, ties, zeros
SAMPLES = {
    "odd": [
        0.42,
        -1.31,
        2.07,
        0.18,
        -0.66,
        1.52,
        -2.4,
        0.91,
        3.3,
        -0.05,
        1.17,
        -0.83,
        0.29,
        2.61,
        -1.74,
    ],
    "even": [
        1.9,
        0.2,
        4.4,
        0.7,
        2.6,
        0.1,
        1.3,
        3.8,
        0.5,
        2.2,
        0.9,
        6.1,
        0.3,
        1.6,
        0.4,
        2.9,
    ],
    "small": [0.3, -1.2, 2.5, 0.1, -0.4, 1.9, -2.2],
    "ties": [1.0, 2.0, 2.0, -1.0, 3.0, 3.0, 3.0, -2.0, 0.0, 1.0, 0.0, -3.0],
    "zeros": [-1.0, 0.0, 1.0, 2.0, -2.0, 0.0],
}


# seeded calls of symmetrybind.legacy's resampling functions, as
# (function, sample, arguments besides the sample)
RESAMPLING_CASES = (
    [
        (name, sample, {"mu": mu})
        for name in ("randomize_sign", "reflected_boot")
        for sample in ("small", "ties")
        for mu in (0.0, 0.4)
    ]
    + [
        (
            "boot_sample",
            "odd",
            {
                "mu_param": mu_param,
                "B": 20,
                "null_method": null_method,
                "stat": stat,
                "k": parameter(stat),
                "known_mean": known_mean,
            },
        )
        for stat in ("B1", "KS", "MOI", "NAC2")
        for null_method in ("sign", "reflect")
        for mu_param, known_mean in ((0.0, False), (0.2, False), (0.3, True))
    ]
    + [
        (
            "mn_boot_sample",
            "even",
            {
                "mu_param": mu_param,
                "B": 10,
                "stat": stat,
                "k": parameter(stat),
                "known_mean": known_mean,
            },
        )
        for stat in ("CM", "K2U", "NAI")
        for mu_param, known_mean in ((0.0, False), (0.25, False), (1.5, True))
    ]
)
RESAMPLING_SEED = 3

# seeded calls of symmetrybind.legacy.symmetry_test, as (sample, arguments besides
# the sample)
TEST_CASES = [
    (
        sample,
        {
            "stat": stat,
            "mu": mu,
            "B": 200,
            "boot_method": boot_method,
            "trim": trim,
            "k": parameter(stat),
        },
    )
    for sample in ("odd", "even")
    for stat in ("B1", "FM", "MOK", "BHC1")
    for boot_method in ("sign", "reflect")
    for mu, trim in ((None, 0.0), (None, 0.2), (0.6, 0.0))
]
TEST_SEED = 7


def case_id(*parts: typing.Any) -> str:
    """Name of a case, from its parts."""
    flat = []
    for part in parts:
        if isinstance(part, dict):
            flat += [f"{k}={v}" for k, v in part.items()]
        else:
            flat.append(str(part))
    return ",".join(flat)


def to_r_literal(value: typing.Any) -> str:
    """Python argument -> equivalent R expression."""
    if value is None:
        return "NULL"
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}"
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Inf" if value > 0 else "-Inf"
        return f"{float(value):.17g}"
    if isinstance(value, str):
        return json.dumps(value)
    values = list(np.asarray(value).ravel())
    if not values:
        return "numeric()"
    return f"c({', '.join(to_r_literal(v) for v in values)})"


def to_r_args(kwargs: typing.Dict[str, typing.Any]) -> str:
    return ", ".join(f"{k}={to_r_literal(v)}" for k, v in kwargs.items())


def to_r_call(name: str, kwargs: typing.Dict[str, typing.Any]) -> str:
    """R expression that calls symmetry's C++ function behind
    symmetrybind.legacy.<name>, with the same arguments."""
    if name in RESAMPLERS:
        return f"symmetry:::{name}({to_r_args(kwargs)})"
    # by position: the C++ names the parameter of some statistics a, not k
    values = ", ".join(to_r_literal(value) for value in kwargs.values())
    return f"symmetry:::{name}_Cpp({values})"


class RSession:
    def __init__(self, rscript: str) -> None:
        self.rscript = rscript

    def eval(self, code: str) -> typing.Any:
        """Evaluate R code; its last value is returned via JSON."""
        script = f"{R_PRELUDE}\n.result <- local({{\n{code}\n}})\n"
        script += "cat(.tojson(.result))\n"
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "script.R"
            path.write_text(script)
            completed = subprocess.run(
                [self.rscript, "--vanilla", str(path)],
                capture_output=True,
                text=True,
                timeout=300,
            )
        if completed.returncode != 0:
            raise RuntimeError(f"R failed:\n{completed.stderr}")
        return json.loads(completed.stdout)

    def call_symmetry(
        self, name: str, seed: typing.Optional[int] = None, **kwargs
    ) -> typing.Any:
        """Call symmetry's C++ function behind symmetrybind.legacy.<name>
        in R, with the same arguments."""
        setup = "" if seed is None else f"set.seed({seed})\n"
        return self.eval(f"{setup}{to_r_call(name, kwargs)}")


def _find_rscript() -> typing.Optional[str]:
    return os.environ.get("SYMMETRYBIND_RSCRIPT") or shutil.which("Rscript")


@pytest.fixture(scope="session")
def r() -> RSession:
    def unavailable(reason: str) -> None:
        if os.environ.get("SYMMETRYBIND_REQUIRE_R"):
            pytest.fail(reason)
        pytest.skip(reason)

    rscript = _find_rscript()
    if rscript is None:
        unavailable("Rscript not found; see tests/install_r_env.py")
    session = RSession(rscript)
    try:
        (version,) = session.eval('as.character(packageVersion("symmetry"))')
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        unavailable(f"R with symmetry unavailable: {e}")
    if version != symmetrybind.symmetry_version:
        unavailable(
            f"R has symmetry {version}, symmetrybind binds "
            f"{symmetrybind.symmetry_version}"
        )
    return session


def assert_matches_r(
    actual: typing.Any, expected: typing.Any, rtol: float = 0.0
) -> None:
    """Compare a symmetrybind result with its JSON-ified R counterpart.

    R has no scalars, so a length-1 R vector matches a python scalar.
    Numbers must match to within rtol, exactly by default (NaN matches
    NaN).
    """
    actual = np.atleast_1d(np.asarray(actual, dtype=float))
    expected = np.asarray(expected, dtype=float).reshape(-1)
    if rtol:
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=0.0)
    else:
        np.testing.assert_array_equal(actual, expected)


def check(
    r: RSession,
    name: str,
    seed: typing.Optional[int] = None,
    rtol: float = 0.0,
    **kwargs,
) -> typing.Any:
    """Call symmetrybind.legacy.<name> and its counterpart in R with the
    same arguments (and seed), and require the same result."""
    if seed is not None:
        symmetrybind.legacy.set_seed(seed)
    actual = getattr(symmetrybind.legacy, name)(**kwargs)
    expected = r.call_symmetry(name, seed=seed, **kwargs)
    assert_matches_r(actual, expected, rtol=rtol)
    return actual
