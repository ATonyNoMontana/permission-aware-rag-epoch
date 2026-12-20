# Contributing

1. Fork, create a branch, install with `pip install -e .[dev]` (or `pip install -r requirements.txt pytest`).
2. Run `pytest -q`; all tests must pass.
3. Experiments belong in `experiments/` and must write to `results/`.
4. Open a pull request describing the change and any effect on reported numbers.
