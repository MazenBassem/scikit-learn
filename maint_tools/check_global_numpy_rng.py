#!/usr/bin/env python
"""Detect calls to the global NumPy random number generator in test files.

Tests must use a local ``np.random.RandomState`` (or ``default_rng``) instead
of module-level helpers such as ``np.random.rand`` / ``np.random.randint``.
Global RNG calls make tests order-dependent and can hide seed-sensitive
failures behind a "lucky" default seed.

Seed-sensitive tests should accept the ``global_random_seed`` fixture so that
CI can sweep them across seeds 0-99 via ``SKLEARN_TESTS_GLOBAL_RANDOM_SEED``.

Exit status is non-zero when new violations are found.  Existing violations
are grandfathered via ``_ALLOWLIST`` below and will be removed as follow-up
PRs convert each file.
"""

# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import re
import sys
from pathlib import Path

# Functions on the numpy.random module that draw from the implicit global
# RandomState singleton.  This intentionally excludes RandomState,
# default_rng, Generator, SeedSequence and the like.
_FORBIDDEN_FUNCS = (
    "beta",
    "binomial",
    "bytes",
    "chisquare",
    "choice",
    "dirichlet",
    "exponential",
    "f",
    "gamma",
    "geometric",
    "gumbel",
    "hypergeometric",
    "laplace",
    "logistic",
    "lognormal",
    "logseries",
    "multinomial",
    "multivariate_normal",
    "negative_binomial",
    "noncentral_chisquare",
    "noncentral_f",
    "normal",
    "pareto",
    "permutation",
    "poisson",
    "power",
    "rand",
    "randint",
    "randn",
    "random",
    "random_integers",
    "random_sample",
    "ranf",
    "rayleigh",
    "sample",
    "seed",
    "shuffle",
    "standard_cauchy",
    "standard_exponential",
    "standard_gamma",
    "standard_normal",
    "standard_t",
    "triangular",
    "uniform",
    "vonmises",
    "wald",
    "weibull",
    "zipf",
)

# Match e.g. ``np.random.rand(`` or ``numpy.random.rand(`` but not
# ``np.random.RandomState`` / ``np.random.random.__doc__`` etc.
_PATTERN = re.compile(
    r"\b(?:np|numpy)\.random\.(?:" + "|".join(_FORBIDDEN_FUNCS) + r")\s*\("
)

# Files that currently contain global RNG calls.  Shrink this set as each
# file is converted to use a local RandomState / global_random_seed.
# Adding new entries here is not allowed.
_ALLOWLIST = frozenset()


def _iter_test_files(root):
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if "/tests/" in rel or rel.startswith("tests/"):
            yield path


def _scan(root):
    violations = {}
    for path in _iter_test_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            if _PATTERN.search(line):
                rel = path.relative_to(root.parent).as_posix()
                violations.setdefault(rel, []).append((lineno, line.rstrip()))
    return violations


def main(argv=None):
    strict = "--strict" in (argv or sys.argv[1:])

    sklearn_root = Path(__file__).resolve().parent.parent / "sklearn"
    violations = _scan(sklearn_root)

    offending = set(violations)
    stale = _ALLOWLIST - offending
    if strict:
        new = offending
    else:
        new = offending - _ALLOWLIST

    status = 0

    if new:
        status = 1
        header = (
            "Global NumPy RNG calls found in test files. Use a local "
            "np.random.RandomState instead (seeded from the "
            "global_random_seed fixture when the test is seed-sensitive):"
        )
        print(header + "\n")
        for rel in sorted(new):
            for lineno, line in violations[rel]:
                print(f"  {rel}:{lineno}: {line.strip()}")
        print()

    if stale:
        status = 1
        print(
            "The following allowlist entries no longer contain violations "
            "and should be removed from _ALLOWLIST in "
            "maint_tools/check_global_numpy_rng.py:\n"
        )
        for rel in sorted(stale):
            print(f"  {rel}")
        print()

    if status == 0:
        n_allowed = len(offending & _ALLOWLIST)
        msg = "OK: no new global np.random usage detected in sklearn tests"
        if n_allowed and not strict:
            msg += f" ({n_allowed} legacy file(s) remain on the allowlist)"
        print(msg + ".")

    return status


if __name__ == "__main__":
    sys.exit(main())
