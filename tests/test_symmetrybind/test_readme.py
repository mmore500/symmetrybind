import pathlib
import re

import pytest
import symmetrybind

README = pathlib.Path(__file__).resolve().parents[2] / "README.md"


def test_readme_usage_example():
    if not README.exists():
        pytest.skip("README.md not available")
    (example,) = re.findall(r"```python3\n(.*?)```", README.read_text(), re.S)
    namespace = {}
    exec(example, namespace)
    result = namespace["result"]
    # an exponential sample is far from symmetric
    assert result.pvalue < 0.01
    assert namespace["statistic"] == result.statistic
    assert namespace["replicates"].shape == (1000,)


def test_readme_statistics():
    if not README.exists():
        pytest.skip("README.md not available")
    readme = README.read_text()
    names = set(re.findall(r"`([A-Z][A-Z0-9]+)`", readme)) - {"B"}
    assert names == set(symmetrybind.legacy.__all__) - {
        "randomize_sign",
        "reflected_boot",
        "boot_sample",
        "mn_boot_sample",
        "set_seed",
        "get_rng_state",
        "set_rng_state",
    }
