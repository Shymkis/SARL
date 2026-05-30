# common (legacy shared modules)

Original-API surrogate and RL-agent helpers used by the legacy environment
code under `experiments/common/envs/{gridworld,sam}/`. These were the shared
modules before the per-chapter refactor.

## Layout

- `rl/`
  - `rl_agent.py` -- abstract base RL-agent interface
- `surrogates/`
  - `decision_tree.py` -- `Decision_Tree`, `learn_decision_tree`, `entropy`,
    `gini`, `plurality_value`, `variance`, `average_value`
  - `linear_regression.py` -- `LinearRegressionSurrogate`
  - `random_forest.py` -- `RandomForestSurrogate`

## Why this still exists

The legacy `Grid_World.py` and `Sharks_Minnows_RL.py` modules import from
`common.surrogates.decision_tree` (importing `learn_decision_tree`,
`entropy`, etc.). The newer surrogate abstractions in
`experiments/common/surrogates/` provide a different (chapter-3) API and do
not re-export these names. Top-level `common/` is preserved so the legacy
env code keeps working without modification.

For new code, prefer `experiments/common/surrogates/`.
