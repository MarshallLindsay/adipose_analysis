# Adipose analysis

Analysis of adipose microscopy images (CZI). Source code lives in `src/`.

## Tests

Tests use pytest. Configuration is in `pyproject.toml`: the suite is `tests/`, and `src/` is on the import path so tests can `import utils` and `import main`.

### Run the tests

From the project root:

```bash
python -m pytest
```

Pytest collects every `test_*` function in files named `test_*.py` or `*_test.py` under `tests/`.

### Add a test

Create a new file under `tests/` when the tests cover a different part of the project, for example `tests/test_utils.py`. Each test is its own function:

```python
def test_get_file_paths_returns_matching_files(tmp_path):
    ...
```

Shared setup belongs in `tests/conftest.py` as fixtures.

A few conventions that keep the suite easy to run:

1. Name files `test_*.py` and functions `test_*`. Pytest only collects those names.
2. Give each test one behavior, and keep tests independent of each other.
3. Put repeated setup in a fixture in `tests/conftest.py` instead of copying it into each test.
