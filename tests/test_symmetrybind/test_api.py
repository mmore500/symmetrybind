import inspect
import pathlib
import re
import subprocess
import sys
import threading

import numpy as np
import pytest

import symmetrybind
from symmetrybind import legacy

from ..conftest import RESAMPLERS, SAMPLES, STATISTICS

ROOT = pathlib.Path(__file__).resolve().parents[2]
SYMMETRY = ROOT / "vendor" / "symmetry"

# symmetry's exports that symmetrybind leaves out
UNBOUND = {"boot_sample_lm", "simulate_garch"}


def symmetry_exports():
    exports = SYMMETRY / "src" / "RcppExports.cpp"
    if not exports.exists():
        pytest.skip("vendor/symmetry not checked out")
    return re.findall(r"^// (\w+)$", exports.read_text(), re.M)


def test_symmetry_version():
    description = SYMMETRY / "DESCRIPTION"
    if not description.exists():
        pytest.skip("vendor/symmetry not checked out")
    (version,) = re.findall(
        r"^Version:\s*(\S+)$", description.read_text(), re.M
    )
    assert symmetrybind.symmetry_version == version


def test_every_export_in_scope_is_bound():
    exports = symmetry_exports()
    assert len(exports) == 29
    assert UNBOUND < set(exports)
    for export in set(exports) - UNBOUND:
        name = re.sub(r"_Cpp$", "", export)
        assert callable(getattr(legacy, name)), name
        assert name in legacy.__all__
    for name in UNBOUND:
        assert not hasattr(legacy, name)


def test_legacy_namespace():
    rng = {"set_seed", "get_rng_state", "set_rng_state"}
    test = {"symmetry_test", "SymmetryTestResult"}
    assert set(legacy.__all__) == (
        set(STATISTICS) | set(RESAMPLERS) | rng | test
    )
    for name in legacy.__all__:
        assert hasattr(legacy, name), name
    assert not hasattr(legacy, "symmetry_version")


def test_top_level_namespace():
    assert symmetrybind.__all__ == ["legacy", "symmetry_version"]
    for name in "symmetry_test", "set_seed":
        assert not hasattr(symmetrybind, name)


def test_default_arguments():
    x = SAMPLES["odd"]
    legacy.set_seed(1)
    explicit = legacy.boot_sample(x, 0.0, 5, "sign", "B1", 0.0, False)
    legacy.set_seed(1)
    np.testing.assert_array_equal(
        legacy.boot_sample(x, 0.0, 5, "sign", "B1"), explicit
    )
    legacy.set_seed(1)
    explicit = legacy.mn_boot_sample(x, 0.0, 5, "B1", 0.0, 8.0 / 9, False)
    legacy.set_seed(1)
    np.testing.assert_array_equal(
        legacy.mn_boot_sample(x, 0.0, 5, "B1"), explicit
    )


def test_docstrings():
    assert "MOI_Cpp" in inspect.getdoc(legacy.MOI)
    assert "boot_sample" in inspect.getdoc(legacy.boot_sample)


def test_type_stubs_up_to_date():
    symmetry_exports()  # skip without vendor/symmetry
    completed = subprocess.run(
        [sys.executable, str(ROOT / "src" / "gen_bindings.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_threads():
    # calls are serialized, each seeing a whole stretch of the RNG's stream
    x = SAMPLES["even"]
    legacy.set_seed(4)
    first = legacy.boot_sample(x, 0.0, 300, "sign", "MOK", 2.0)
    second = legacy.boot_sample(x, 0.0, 300, "sign", "MOK", 2.0)
    results = []

    def work():
        results.append(legacy.boot_sample(x, 0.0, 300, "sign", "MOK", 2.0))

    legacy.set_seed(4)
    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 2
    np.testing.assert_array_equal(results[0], first)
    np.testing.assert_array_equal(results[1], second)


class _Interrupt(Exception):
    pass


@pytest.mark.skipif(
    not hasattr(__import__("signal"), "setitimer"), reason="needs setitimer"
)
def test_signal_interrupts_resampling():
    import signal
    import time

    def handler(signum, frame):
        raise _Interrupt

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, 0.2)
    start = time.monotonic()
    try:
        with pytest.raises(_Interrupt):
            # takes minutes if not interrupted
            legacy.boot_sample(SAMPLES["even"], 0.0, 10**7, "sign", "K2")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert time.monotonic() - start < 5
    # the lock was released, and the RNG still works
    legacy.set_seed(1)
    assert len(legacy.randomize_sign(SAMPLES["small"], 0.0)) == 7
