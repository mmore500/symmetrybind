"""Python bindings for the C++ core of the symmetry R package.

symmetry's functions are in ``symmetrybind.legacy``. symmetrybind is
versioned independently of symmetry; ``symmetry_version`` gives the version
of symmetry it wraps.
"""

from . import legacy
from ._core import _symmetry_version as symmetry_version

__author__ = "Matthew Andres Moreno"
__email__ = "m.more500@gmail.com"
__version__ = "0.1.0"

__all__ = ["legacy", "symmetry_version"]
