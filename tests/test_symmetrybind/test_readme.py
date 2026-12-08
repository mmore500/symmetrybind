import pathlib
import re

import pytest

from symmetrybind import legacy

from ..conftest import RESAMPLERS, STATISTICS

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
    # the code strings it lists
    names = set(re.findall(r"`([A-Z][A-Z0-9]+)`", readme)) - {"B"}
    assert names == set(STATISTICS)
    # its table of where each of symmetry's functions is
    table = dict(
        re.findall(
            r"^- `(\S+)` -> `symmetrybind\.legacy\.(\w+)`$", readme, re.M
        )
    )
    expected = {f"symmetry::{name}": name for name in STATISTICS}
    expected["symmetry::symmetry_test"] = "symmetry_test"
    expected.update({f"symmetry:::{name}": name for name in RESAMPLERS})
    assert table == expected
    assert set(table.values()) < set(legacy.__all__)
