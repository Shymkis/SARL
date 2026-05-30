# new_domains

Cross-domain extension of SARL: discrete matrix games, partial-information
card games, and cooperative Hanabi-Lite.

**Dissertation chapter:** Ch. 7 (Cross-Domain Extension and Dynamic Context
Switching).

## What's in here

- `train_rps_sarl.py` -- Rock-Paper-Scissors under SARL
- `train_poker_sarl.py` -- Kuhn Poker
- `train_leduc_sarl.py` -- Leduc Hold'em (deeper card game)
- `train_hanabi_sarl.py` -- Hanabi-Lite cooperative variant
- `eval_cardgame_adaptive.py` -- adaptive-adversary evaluation across
  card-game domains
- `envs/` -- domain-specific environment implementations
- `configs/` -- per-domain configs

## Quickstart

```bash
python -m experiments.new_domains.train_rps_sarl --episodes 100 --seed 0
```

RPS converges quickly (500 episodes is enough). Card games use 1000 episodes
in the dissertation.
