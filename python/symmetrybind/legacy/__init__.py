"""symmetry's functions, under their R names.

``symmetry_test`` runs a test of symmetry, as symmetry's function of that
name does for numeric data. The rest are symmetry's C++ functions, minus
their _Cpp suffix: the statistics take a centred sample and return a number,
and the resampling functions return arrays. R's random number generator is
included, so ``set_seed(n)`` gives the same stream as ``set.seed(n)`` in R.
"""

from .. import _core
from .._core import *  # noqa: F401
from .._rng import get_rng_state, set_rng_state, set_seed
from ._symmetry_test import SymmetryTestResult, symmetry_test

__all__ = [name for name in dir(_core) if not name.startswith("_")] + [
    "SymmetryTestResult",
    "symmetry_test",
    "get_rng_state",
    "set_rng_state",
    "set_seed",
]

del _core
