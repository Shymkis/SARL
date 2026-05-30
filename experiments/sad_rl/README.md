# sad_rl

Surrogate-Augmented Deception (SAD-RL): the original single-sign convention
where `lambda` lived on `[0, 1]` and corresponded only to deception.

**Dissertation chapters:** Ch. 3 (framework introduction), Ch. 4 (initial
SAD-RL findings), Ch. 5 (curriculum and adaptive evaluation extensions).

## What's in here

- `train_agw_curriculum.py` -- AGW SAD-RL with curriculum lambda schedule
- `train_agw_adaptive_curriculum.py` -- adaptive curriculum variant
- `train_agw_rarl.py` -- RARL baseline implementation
- `eval_agw_adaptive.py` -- adaptive-adversary evaluation harness
- `envs/rarl_agw_wrapper.py` -- thin wrapper that adds RARL step semantics
  to the underlying `AdversarialGridWorld`
- `configs/` -- per-experiment YAML/JSON
- `results/` -- training outputs (gitignored; bulk on Zenodo, canonical
  references at `experiments/common/envs/gridworld/models/saved/`)

## Quickstart

```bash
python -m experiments.sad_rl.train_agw_curriculum --episodes 100 --seed 0
```

Full publication-grade run: `--episodes 1000 --seeds 0 1 2`.
