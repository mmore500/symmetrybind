#!/usr/bin/env python3
"""Install genuine R and symmetry, for tests that compare symmetrybind
against R on the fly.

R and symmetry's dependencies come from conda-forge. symmetry itself is not
packaged there, so it is built from vendor/symmetry, the very sources
symmetrybind binds.

Usage:
    python3 tests/install_r_env.py [PREFIX]

Then point the tests at it:
    export SYMMETRYBIND_RSCRIPT=PREFIX/bin/Rscript

Requires py-rattler (pip install "py-rattler==0.28.0").
"""

import asyncio
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import rattler

SYMMETRY = pathlib.Path(__file__).resolve().parents[1] / "vendor" / "symmetry"

SPECS = [
    "r-base>=4.4",
    "r-jsonlite",  # for the tests
    # what symmetry imports and links to
    "r-rcpp",
    "r-rcpparmadillo",
    "r-rdpack",
    # to build symmetry
    "c-compiler",
    "cxx-compiler",
    "fortran-compiler",
    "make",
]


async def install(prefix: pathlib.Path) -> None:
    records = await rattler.solve(
        ["conda-forge"],
        specs=SPECS,
        virtual_packages=rattler.VirtualPackage.detect(),
    )
    await rattler.install(records, target_prefix=prefix)


def build_symmetry(prefix: pathlib.Path) -> None:
    bin_dir = prefix / "bin"
    env = dict(os.environ)
    # R finds its compilers on the PATH
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    # the user's own R libraries and settings are not for this R
    for name in "R_LIBS", "R_LIBS_USER", "R_HOME", "R_PROFILE_USER":
        env.pop(name, None)
    # R compiles a package where it lies; keep vendor/ clean
    with tempfile.TemporaryDirectory() as directory:
        source = shutil.copytree(
            SYMMETRY, pathlib.Path(directory) / "symmetry"
        )
        subprocess.run(
            [str(bin_dir / "R"), "CMD", "INSTALL", "--no-docs", str(source)],
            check=True,
            env=env,
        )


def main() -> int:
    prefix = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".r-env")
    prefix = prefix.resolve()
    asyncio.run(install(prefix))
    build_symmetry(prefix)
    print(prefix / "bin" / "Rscript")
    return 0


if __name__ == "__main__":
    sys.exit(main())
