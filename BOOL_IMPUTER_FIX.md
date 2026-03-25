# Fix: SimpleImputer and MissingIndicator Boolean Dtype Support

## Problem

When a NumPy array with `dtype=bool` (kind `'b'`) was passed to `SimpleImputer`
with `strategy="most_frequent"` or `strategy="constant"`, imputation failed with:

```
ValueError: SimpleImputer does not support data with dtype bool.
```

The same error occurred with `MissingIndicator`.

### Root Cause

Two factors combined to cause the failure:

1. **`_validate_input` used `dtype=None`** for `most_frequent`/`constant` strategies,
   which lets NumPy preserve the original dtype. For boolean input, the array stays
   `dtype=bool` (kind `'b'`).

2. **The dtype whitelist at line 382** only allowed kinds `('i', 'u', 'f', 'O')` —
   boolean kind `'b'` was not included, triggering the `ValueError`.

Additionally, even if the whitelist were extended, **`scipy.stats.mode` rejects
boolean arrays** since SciPy 1.11 (`TypeError: Argument 'a' is not recognized as
numeric`), so the `most_frequent` strategy would crash downstream regardless.

Note: `mean` and `median` strategies were unaffected because they force
`dtype=FLOAT_DTYPES`, which upcasts bool to float64 before the check.

## Solution — Approach B (Unconditional bool→int8 upcast)

Added a bool-to-int8 upcast in `_validate_input` for both `SimpleImputer` and
`MissingIndicator`, placed after `validate_data()` returns and before the
`dtype.kind` whitelist check:

```python
if X.dtype.kind == "b":
    X = X.astype(np.int8)
```

### Why this approach

| Criteria            | Assessment |
|---------------------|------------|
| **Correctness**     | int8 is semantically equivalent to bool (True→1, False→0) and is accepted by all downstream operations including `scipy.stats.mode` |
| **Consistency**     | Matches behavior of `KNNImputer`, `IterativeImputer`, and `mean`/`median` strategies, all of which upcast bool via `FLOAT_DTYPES` |
| **Simplicity**      | Single insertion point per class; 3 lines each |
| **Future-proofing** | Unconditional placement means new strategies cannot re-introduce the bug |
| **No regressions**  | Full test suite (304 tests) passes |

### Files Modified

- **`sklearn/impute/_base.py`** — Added bool→int8 upcast in:
  - `SimpleImputer._validate_input` (after line 379)
  - `MissingIndicator._validate_input` (after line 959)

- **`sklearn/impute/tests/test_impute.py`** — Added 3 new test functions (6 test cases):
  - `test_simple_imputer_bool_dtype` — parametrized over all 4 strategies
  - `test_missing_indicator_bool_dtype` — verifies indicator mask correctness
  - `test_simple_imputer_bool_fit_transform_consistency` — verifies fit/transform round-trip

### Test Matrix Verified

| Scenario                                | Result |
|-----------------------------------------|--------|
| `most_frequent` + bool dense            | Pass   |
| `constant` + bool dense                 | Pass   |
| `mean` + bool dense                     | Pass   |
| `median` + bool dense                   | Pass   |
| `MissingIndicator` + bool dense         | Pass   |
| `fit(bool)` then `transform(bool)`      | Pass   |
| `fit(bool)` then `transform(int)`       | Pass   |
| `fit(int)` then `transform(bool)`       | Pass   |
| Bool sparse CSC                         | Pass   |
| Full regression suite (304 tests)       | Pass   |
