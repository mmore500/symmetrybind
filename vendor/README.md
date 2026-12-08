# vendor

Third-party sources, as git submodules kept unmodified so a diff against upstream stays empty.
Any fixes live in `src/` instead.

- `symmetry/`: <https://github.com/cran/symmetry>, pinned to CRAN tag `0.2.3`. MIT.
- `r-source/`: <https://github.com/wch/r-source> (a mirror of R's sources), pinned to tag `tags/R-4-5-3`, as a shallow submodule. GPL (>= 2). Only R's math library (`src/nmath`) and a few headers are built, and only those go in the sdist.

To upgrade, check out a new tag in the submodule and commit the bump.
