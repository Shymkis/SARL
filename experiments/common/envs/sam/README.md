# sam (Sharks and Minnows)

Continuous-dynamics 2D pursuit-evasion environment. Multiple sharks chase
multiple minnows across a 1000x1000 arena under heterogeneous max-velocity
and max-maneuverability draws.

Original authors: Matthew Giacovelli and Joe Shymanski.

## Domain summary

- 1000x1000 arena, dt = 0.01
- Minnows spawn at `(0, [0, 1000])`; sharks at `(1000, [0, 1000])`
- Minnow goal: reach the boundary `(x, 1000)` for some agent
- Shark goal: capture (within `capture_radius`) before the minnows escape
- Agents are heterogeneous: each has a randomly drawn max-velocity and
  max-maneuverability

## What's in here

- `Sharks_Minnows.py`, `Sharks_Minnows_RL.py` -- environment definitions
  (vanilla and RL-wrapped)
- `Objects.py` -- agent classes
- `policies.py` -- handcrafted policies
- `wta.py` -- weapon-target-assignment helpers
- `Graph_Scene.py`, `Probability_Field.py`, `Trajectory_Planner.py` --
  rendering, threat fields, trajectory orchestration
- `models/` -- DQN/PPO/DDPG/TD3 agents and canonical reference
  checkpoints under `models/saved/` (about 63 files; allowlisted by
  `.gitignore`)
- `surrogates/` -- legacy decision-tree, random-forest,
  linear-regression surrogates
- `train_sam_final.py`, `train_sam_curriculum.py`,
  `sam_surrogate_ablation_experiment.py` -- legacy scripts that produced
  Ch. 4 / Ch. 6 SaM results (kept for reproducibility)

## Quickstart

```bash
python experiments/common/envs/sam/Sharks_Minnows_RL.py
```

Per-chapter SaM training entry points live in `experiments/sad_rl/` and
`experiments/sarl_unified/`.
