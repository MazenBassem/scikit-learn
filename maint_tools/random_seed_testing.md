# Random-seed testing in scikit-learn

This document explains the tooling that keeps scikit-learn's test suite free
of order-dependent randomness and catches seed-sensitive test failures before
they reach `main`.

## Why this matters

Calling the **global** NumPy RNG (`np.random.rand`, `np.random.randint`,
`np.random.seed`, …) inside tests causes two problems:

1. **Order dependence** – the global RNG is shared across the whole process,
   so a test's data depends on every test that ran before it. Re-ordering,
   parallelising, or filtering tests changes outcomes.
2. **Hidden seed sensitivity** – a test that "happens to pass" under the
   default seed may fail under a different one. Without systematic seed
   sweeping these flakes only surface on nightly/CI runs.

Tests must instead use a **local** RNG:

```python
# Seed-sensitive test: accept the fixture so CI can sweep seeds 0–99
def test_convergence(global_random_seed):
    rng = np.random.RandomState(global_random_seed)
    X = rng.randn(100, 5)
    ...

# Shape / API test: fixed seed is fine, no sweep overhead
def test_output_shape():
    rng = np.random.RandomState(0)
    X = rng.rand(10, 3)
    ...
```

## 1. Lint check – `check_global_numpy_rng.py`

Scans every file under `sklearn/**/tests/` for calls to the global NumPy RNG
and fails CI if any are found.

```bash
# Default: ignore legacy files on the allowlist
python maint_tools/check_global_numpy_rng.py

# Strict: report everything, including allow-listed files
python maint_tools/check_global_numpy_rng.py --strict
```

This runs automatically as part of `build_tools/linting.sh`. The allowlist
also fails if it contains **stale** entries, so it is guaranteed to shrink
over time.

## 2. Seed sweep – `--only-global-random-seed`

The `global_random_seed` pytest fixture parametrises a test over one or more
seeds controlled by the `SKLEARN_TESTS_GLOBAL_RANDOM_SEED` environment
variable (default `42`, range `0-99`, or `all`).

The `--only-global-random-seed` flag deselects every test that does **not**
use the fixture, so a full 100-seed sweep runs only the seed-sensitive subset
instead of the entire 40k-test suite.

```bash
# Run every seed-sensitive test across all 100 seeds
SKLEARN_TESTS_GLOBAL_RANDOM_SEED=all \
    pytest --only-global-random-seed sklearn/

# Same, but restricted to one module and parallelised
SKLEARN_TESTS_GLOBAL_RANDOM_SEED=all \
    pytest --only-global-random-seed -n auto sklearn/linear_model/

# Sweep a custom seed range
SKLEARN_TESTS_GLOBAL_RANDOM_SEED=0-9 \
    pytest --only-global-random-seed sklearn/

# List the tests that would run, without executing them
pytest --only-global-random-seed --collect-only -q sklearn/
```

### Recommended CI job

```yaml
# Nightly full seed sweep of seed-sensitive tests
env:
  SKLEARN_TESTS_GLOBAL_RANDOM_SEED: all
run: pytest --only-global-random-seed -n auto sklearn/
```

## Converting a legacy test

1. Replace `np.random.xxx(...)` with a local `rng.xxx(...)`.
2. If the test's assertions depend on the random values, accept
   `global_random_seed` and seed the RNG from it. Otherwise use a fixed seed
   such as `np.random.RandomState(0)` to avoid 100× parametrisation overhead.
3. Remove the file from `_ALLOWLIST` in
   `maint_tools/check_global_numpy_rng.py` (the check fails on stale entries).
4. Run the sweep locally before pushing:

   ```bash
   SKLEARN_TESTS_GLOBAL_RANDOM_SEED=all \
       pytest --only-global-random-seed path/to/test_file.py
   ```

## See also

- `SKLEARN_TESTS_GLOBAL_RANDOM_SEED` – full documentation in
  `doc/computing/parallelism.rst`
- `sklearn/conftest.py::pytest_generate_tests` – fixture implementation
