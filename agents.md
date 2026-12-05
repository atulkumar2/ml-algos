# Agent guide

## Purpose

This repository is a place to implement and try machine learning ideas. It currently starts with four small classifiers and an Iris experiment, but it is expected to grow to include more algorithms, datasets, and experiments. Prefer clear, reproducible work over a single benchmark score.

## Current layout

- `algorithms.py`: the initial classifiers and feature scaler.
- `experiment.py`: the initial Iris experiment and command-line interface.
- `data/iris.csv`: the included UCI Iris dataset; keep its attribution in `README.md`.
- `tests/`: correctness checks for current code.

These paths describe the starting point, not a required layout for future work. As the repository grows, group related code and experiments into focused modules or directories instead of extending one large file indefinitely.

## Good practices

- Keep reusable algorithms and preprocessing separate from experiment-specific data loading and reporting. Give modules, functions, and variables descriptive names; add concise docstrings for public code.
- Make experiments easy to repeat. Document the objective, dataset, run command, configuration, random seed, and expected outputs near each experiment or in `README.md`.
- Prevent data leakage. Split data before fitting preprocessing, fit transformations on training rows only, and reserve test data for final evaluation rather than model selection.
- Compare against a simple baseline. Choose metrics suited to the task and dataset, and report the split or validation method alongside results. Avoid broad claims from one score.
- Add focused tests for algorithm behavior, edge cases, and data handling. When changing an existing workflow, update its tests and documentation, then run the relevant checks.
- Add dependencies when they help an experiment. Document installation and record versions needed to reproduce results. The current Iris example runs on Python 3.10+ with only the standard library.
- Preserve dataset sources, licenses, and any important preparation steps. Keep secrets and sensitive data out of the repository; document large or generated artifacts before committing them.

## Current checks

Run `python3 -m unittest discover -s tests` for the existing checks and `python3 experiment.py` for the initial Iris workflow. Add appropriate verification commands as new parts of the repository are introduced.
