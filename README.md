# SARL: Surrogate-Augmented Reinforcement Learning

Companion code for the doctoral dissertation
*Surrogate-Augmented Reinforcement Learning: Controllable Predictability for
Robust and Aligned Agents*
(Joe Shymanski, University of Tulsa, 2026).

SARL treats policy **modelability** (the degree to which an agent's behavior
can be predicted by an external surrogate) as a first-class, tunable learning
objective. A signed alignment parameter `lambda` in `[-1, +1]` interpolates an
agent's behavior from strategic deception through neutrality to deliberate
transparency, all within a single reward formulation:

```
R = (1 - |lambda|) * P + lambda * (2A - 1)
```

where `P` is the task performance signal and `A` is the surrogate's predictive
accuracy on the agent's actions.

The dissertation's central empirical finding is **non-monotonic robustness**:
agents trained at intermediate `|lambda|` (about 0.5) outperform both neutral
(`lambda = 0`) and extreme (`|lambda| = 1`) settings under adaptive
adversaries.

## Citation

```bibtex
@phdthesis{shymanski2026sarl,
  author = {Joe Shymanski},
  title  = {Surrogate-Augmented Reinforcement Learning:
            Controllable Predictability for Robust and Aligned Agents},
  school = {The University of Tulsa},
  year   = {2026},
  type   = {Ph.D. dissertation},
  url    = {https://github.com/Shymkis/SARL}
}
```

The full text is bundled at `dissertation/dissertation.pdf`.

## Repository structure

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── CONVENTIONS.md            (MORL/SARL sign conventions)
├── requirements.txt
├── common/                   (legacy shared modules used by gridworld/sam)
├── dissertation/             (LaTeX source + final PDF)
├── experiments/
│   ├── common/               (shared SARL infrastructure)
│   │   ├── agents/           (DQN, PPO base agents)
│   │   ├── surrogates/       (surrogate model abstractions)
│   │   ├── training/         (SARL, MORL, RARL trainers)
│   │   ├── evaluation/       (adaptive-adversary protocol)
│   │   ├── envs/
│   │   │   ├── gridworld/    (Adversarial Grid World env + canonical checkpoints)
│   │   │   └── sam/          (Sharks and Minnows env + canonical checkpoints)
│   │   └── utils/
│   ├── sad_rl/               (Surrogate-Augmented Deception)
│   ├── sarl_unified/         (Full unified SARL spectrum)
│   ├── benchmarking/         (Cross-surrogate family analysis)
│   ├── new_domains/          (RPS, Kuhn Poker, Leduc Holdem, Hanabi-Lite)
│   └── friend_or_foe/        (Friend-or-Foe Grid Navigation)
├── papers/                   (companion paper sources)
└── scripts/
    └── download_checkpoints.py  (fetches bulk checkpoints from Zenodo)
```

## Chapter to code mapping

The experiment folder names are topic-based, not chapter-numbered, because
several folders feed multiple dissertation chapters.

| Dissertation chapter | Code |
|---|---|
| Ch. 1 Introduction | (motivational; no code) |
| Ch. 2 Background and Foundations | (literature review; no code) |
| Ch. 3 The SARL Framework | `experiments/sad_rl/`, `experiments/sarl_unified/` |
| Ch. 4 Core Empirical Evaluation | `experiments/sad_rl/`, `experiments/sarl_unified/`, `experiments/benchmarking/` |
| Ch. 5 Advanced Training and Robustness | `experiments/sad_rl/`, `experiments/sarl_unified/`, `experiments/benchmarking/` |
| Ch. 6 Surrogate Family Analysis | `experiments/benchmarking/` |
| Ch. 7 Cross-Domain Extension and Dynamic Context Switching | `experiments/new_domains/`, `experiments/friend_or_foe/` |
| Ch. 8 Governance and Institutional Implications | (policy analysis; no code) |
| Ch. 9 Conclusions | (synthesis across all) |

## Installation

Tested on Python 3.10 and 3.11.

```bash
git clone https://github.com/Shymkis/SARL.git
cd SARL
python -m venv .venv
. .venv/Scripts/activate    # Windows; on Linux/macOS use ./.venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install PyTorch with CUDA support per pytorch.org.

## Quickstart

Each training script has a `--quick` flag that runs a smoke configuration
(1 seed, ~60 episodes, small grid) in well under a minute on CPU. Use it
to confirm your install works before launching a full run.

```bash
# AGW SAD-RL curriculum (Chs 3-5)
python experiments/sad_rl/train_agw_curriculum.py --quick

# Full SARL spectrum / MORL baseline on AGW (Chs 3-5)
python experiments/sarl_unified/train_agw_morl.py --quick

# Cross-surrogate family benchmark (Chs 4-6)
python experiments/benchmarking/train_agw_multiseed.py --quick

# Card-game domain (Ch. 7)
python experiments/new_domains/train_rps_sarl.py --quick

# FoFGN context switching (Ch. 7)
python experiments/friend_or_foe/train_fofgn_fof.py --quick
```

For real runs, pass `--episodes 1000 --seeds 0 1 2` and the lambda /
target-lam / lambdas flags appropriate to the script (see `--help` on each).
Per-folder READMEs document the full grid of hyperparameters, lambda values,
and seeds used in the dissertation.

## Reproducing dissertation results

The complete training-checkpoint bundle (about 5,000 .pth files, 190 MB) is
distributed via Zenodo:

> **DOI:** TODO -- minted on first release

```bash
python scripts/download_checkpoints.py
```

This fetches the bundle, verifies sha256 hashes against the manifest, and
unpacks files to their expected paths under `experiments/<topic>/results/`.

The repository also ships about 80 canonical reference checkpoints
(~3.3 MB) under `experiments/common/envs/{gridworld,sam}/models/saved/`
so basic evaluation runs work without the bundle.

To retrain from scratch:

```bash
python -m experiments.sad_rl.train_agw_curriculum --episodes 1000 --seeds 0 1 2
```

A full reproduction takes about 2-3 GPU-days on a single mid-range GPU.

## Conventions

`CONVENTIONS.md` documents the SARL sign convention (lambda < 0 is
deception, lambda > 0 is transparency), the asymmetric translation between
single-sign SAD and signed SARL parameters, and the entropy-vs-deception
distinction. Read it before comparing results across papers.

## License

MIT, see `LICENSE`.

## Acknowledgements

This work was supported by the University of Tulsa Tandy School of Computer
Science. Thanks to my advisor Sandip Sen, my committee (Sarra Alqahtani,
Scott Nivison, Bo Hui, Dale Schoenefeld), and the lab.
