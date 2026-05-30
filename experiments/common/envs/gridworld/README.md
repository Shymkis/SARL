# gridworld

Adversarial Grid World (AGW) environment. The 10x10 discrete navigation
domain that produced the central non-monotonic robustness finding in
chapters 4-6 of the dissertation.

## What's in here

- `Grid_World.py` -- core `AdversarialGridWorld` class
- `models/` -- DQN, PPO, DDPG, TD3 agent implementations and the
  canonical reference checkpoints under `models/saved/` (about 18 files,
  450 KB; allowlisted by `.gitignore`)
- `surrogates/` -- legacy decision-tree, random-forest, linear-regression
  surrogates and `surrogate_observer.py`

## Legacy scripts

A handful of scripts in this directory predate the per-chapter refactor in
`experiments/{sad_rl,sarl_unified,benchmarking}/` but still produced
results that appear in the dissertation. The high-confidence list:

- `sad_sat_experiments.py` -- Ch. 4 initial SAD-RL results
- `surrogate_ablation_experiment.py` -- Ch. 6 cross-surrogate audit
- `test_adaptive_adversary_sweep.py` -- Ch. 4 full-spectrum adaptive
  evaluation
- `entropy_vs_deception_analysis.py` -- Ch. 4 "Entropy is not enough"

For the chapter-aligned production scripts, see the topic-named folders
under `experiments/`.

## Transparency mode

`AdversarialGridWorld(surr_reward_mode="transparency", ...)` flips the sign
of the surrogate-accuracy reward term, recovering the SAT (transparency)
side of SARL. See `CONVENTIONS.md` at the repo root for the sign
convention.
