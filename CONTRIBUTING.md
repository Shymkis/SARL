# Contributing to SARL

This repository is the companion to a doctoral dissertation. The primary
artifact is the dissertation itself; the code is preserved as-is for
reproducibility. Contributions are welcome but should be evaluated against
that goal.

## Reporting issues

Before opening an issue:

1. Confirm you can reproduce against the canonical reference checkpoints in
   `experiments/common/envs/{gridworld,sam}/models/saved/`.
2. Check that you have run `pip install -r requirements.txt` in a clean
   virtual environment.
3. Note which dissertation chapter / experiment folder the issue is about.

Open issues on GitHub with a minimal reproducer.

## Pull requests

For bug fixes that affect dissertation results: please attach a comparison
of the affected metric before and after the fix.

For new features (e.g., new domains, new surrogate families): open an issue
first to discuss whether it fits the project scope.

## Code style

- Python 3.10+
- Black-compatible formatting (line length 100)
- Ruff for linting
- Type hints on public functions where they aid readability
- Tests live alongside the module they cover

## Conventions

`CONVENTIONS.md` documents the SARL sign convention. Do not change the
convention silently; flag any sign-related changes prominently in the PR
description.

## Reproducibility expectations

- Every training run accepts `--seed`.
- Configuration is JSON or YAML alongside results.
- Logs include episode, goal_rate (or task metric), surrogate_accuracy,
  adv_accuracy, lambda.
- Default seed for quick tests: 42. For publication-quality work: seeds 0,
  1, 2 (minimum 3).
