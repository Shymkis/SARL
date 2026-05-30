# benchmarking

Cross-surrogate family benchmarking: training agents under one surrogate
family and evaluating against every other family, plus scalability studies
on larger grids.

**Dissertation chapters:** Ch. 4 (full-spectrum AGW + SaM), Ch. 5 (advanced
adaptive evaluation), Ch. 6 (surrogate family analysis -- the central
chapter for this folder).

## What's in here

- `train_agw_multiseed.py`, `train_agw_smooth_lambda.py`,
  `train_agw_smooth_lambda_adversarial.py`,
  `train_agw_randomized_surrogate.py`, `train_agw_single_agent.py` -- AGW
  training variants under different surrogate families and adversarial
  settings
- `eval_rand_surr_v4.py`, `eval_rand_surr_v4_save.py` -- adaptive evaluation
  with randomized-surrogate protocols
- `eval_rarl.py`, `eval_sarl_extended.py`, `eval_sarl_morl_matched.py`,
  `eval_single_agent.py`, `eval_scalability_25x25.py` -- additional
  evaluation entry points
- `analyze_scalability_25x25.py` -- post-processing for the 25x25 grid scaling
  study
- `generate_*` scripts -- figure / trajectory generators consumed by the
  dissertation

## Quickstart

```bash
python -m experiments.benchmarking.train_agw_multiseed --episodes 100 --seed 0
```

The 6 surrogate families x 9 lambda values x 3 seeds grid (576 cells) takes
several GPU-days; checkpoints from the dissertation run are on Zenodo.
