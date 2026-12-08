"""Python bindings for the C++ core of the symmetry R package.

``symmetry_test`` runs a test of symmetry, as symmetry's function of that
name does for numeric data. symmetry's C++ functions are in
``symmetrybind.legacy``. symmetrybind is versioned independently of
symmetry; ``symmetry_version`` gives the version of symmetry it wraps.
"""

from . import legacy
from ._core import _symmetry_version as symmetry_version
from ._rng import set_seed
from ._symmetry_test import SymmetryTestResult, symmetry_test

__author__ = "Matthew Andres Moreno"
__email__ = "m.more500@gmail.com"
__version__ = "0.1.0"

__all__ = [
    "SymmetryTestResult",
    "legacy",
    "set_seed",
    "symmetry_test",
    "symmetry_version",
]
