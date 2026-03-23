# scikit-learn Local Dev Setup

Copy-paste ready commands to build, lint, and test locally.

## 1. One-time setup

```bash
python3 -m venv /tmp/sklearn-venv
/tmp/sklearn-venv/bin/pip install --upgrade pip -q
/tmp/sklearn-venv/bin/pip install cython numpy scipy pytest meson meson-python ninja "ruff==0.12.2" -q
PATH="/tmp/sklearn-venv/bin:$PATH" /tmp/sklearn-venv/bin/pip install --no-build-isolation -e .
```

> **Note:** The `PATH=` prefix is required so meson can find `cython` during the editable build.
> Ruff is pinned to `0.12.2` to match `.pre-commit-config.yaml` — newer versions flag pre-existing code.

## 2. Lint

```bash
/tmp/sklearn-venv/bin/ruff check sklearn/decomposition/_dict_learning.py sklearn/decomposition/tests/test_dict_learning.py
/tmp/sklearn-venv/bin/ruff format --check sklearn/decomposition/_dict_learning.py sklearn/decomposition/tests/test_dict_learning.py
```

## 3. Run tests

```bash
# Single test
PATH="/tmp/sklearn-venv/bin:$PATH" /tmp/sklearn-venv/bin/pytest sklearn/decomposition/tests/test_dict_learning.py::test_dict_learning_omp_transform_n_nonzero_coefs_validation -xvs

# Full test file
PATH="/tmp/sklearn-venv/bin:$PATH" /tmp/sklearn-venv/bin/pytest sklearn/decomposition/tests/test_dict_learning.py -q
```

## 4. Changelog check (towncrier)

```bash
/tmp/sklearn-venv/bin/pip install towncrier -q
/tmp/sklearn-venv/bin/towncrier build --draft --version 1.9
```

Fragments live in `doc/whats_new/upcoming_changes/<module>/<PR>.<type>.rst`.
Types: `major-feature`, `feature`, `efficiency`, `enhancement`, `fix`, `api`, `other`.
