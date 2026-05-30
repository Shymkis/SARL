# sarl_unified

The unified SARL formulation across the full signed alignment range
`lambda` in `[-1, +1]`. This is the chapter-3 reward formulation that
SARL papers and the dissertation refer to.

**Dissertation chapters:** Ch. 3 (framework definition), Ch. 4 (full-spectrum
empirical results), Ch. 5 (advanced training settings).

## What's in here

- `train_agw_morl.py` -- MORL scalarization baseline (entropy-weighted task
  reward) on AGW; comparison anchor for the SARL non-monotonic finding
- `eval_morl_adaptive.py`, `eval_morl_adaptive_obs50.py` -- adaptive-evaluation
  variants of the MORL baseline at different obstacle densities
- `configs/` -- per-experiment configs

## Quickstart

```bash
python -m experiments.sarl_unified.train_agw_morl --episodes 100 --seed 0
```
