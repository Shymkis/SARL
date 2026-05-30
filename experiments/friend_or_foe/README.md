# friend_or_foe

Friend-or-Foe Grid Navigation (FoFGN): contexts where the agent's partner
may be helpful, neutral, or adversarial, and the agent should align its
modelability accordingly. Includes the Leike Friend-or-Foe Box Game,
discrete FoFGN, and continuous-dynamics FoFGN.

**Dissertation chapter:** Ch. 7 (Cross-Domain Extension and Dynamic Context
Switching).

## What's in here

- `envs/fofgn_grid.py` -- discrete Friend-or-Foe Grid Navigation
- `envs/continuous_fofgn.py` -- continuous-dynamics variant (Dubins car)
- `envs/leike_fof.py` -- Leike Friend-or-Foe Box Game implementation
- `envs/agw_fof.py` -- AGW with role-conditioned partner overlays
- `train_fofgn_fof.py` -- discrete FoFGN training
- `train_continuous_fofgn.py`, `train_continuous_fofgn_curriculum.py`,
  `train_continuous_fofgn_deam.py`, `train_continuous_fofgn_oracle.py` --
  continuous FoFGN training variants (vanilla, curriculum lambda,
  DEAM-style baseline, oracle role-classification baseline)
- `train_fof.py`, `train_leike_fof.py` -- earlier FoF training entry points
- `eval_continuous_fofgn_fof.py` -- FoFGN evaluation
- `masters_sardina_baseline.py` -- Masters and Sardina (2017) goal
  recognition baseline
- `models/fof_agent.py` -- FoF agent class
- `configs/` -- per-experiment configs

## Quickstart

```bash
python -m experiments.friend_or_foe.train_fofgn_fof --episodes 100 --seed 0
```

The continuous-FoFGN curriculum result reaches 81.5% goal rate at
`lambda = -0.50` over 200k env steps (matched-compute comparison with the
DEAM baseline).
