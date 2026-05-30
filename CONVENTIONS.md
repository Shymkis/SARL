# SARL Repository Conventions (READ BEFORE TOUCHING MORL OR SIGN-SENSITIVE CODE)

**Last updated:** 2026-04-12
**Owner:** Joe Shymanski
**Audience:** future Claude agents, co-authors, and anyone regenerating figures or tables.

This file is the authoritative reference for the **MORL sign convention**, the
relationship between MORL `w` and SARL `λ`, and the non-obvious AGW vs SaM
asymmetry in how each domain responds to entropy. **Read this file completely
before editing any MORL reward, training script, figure generator, or results
table.** Getting this wrong double-flips the numbers and corrupts every
downstream comparison.

---

## 1. The reward definitions

### SARL (signed λ ∈ [−1, 1])

    R_SARL = (1 − |λ|) · P + λ · (2A − 1)

- `λ < 0` (SAD): agent penalised for being predictable → deception
- `λ > 0` (SAT): agent rewarded for being predictable → transparency
- `λ = 0`: pure task reward

### MORL entropy scalarisation — TRAINING CODE (OLD convention, still in use)

    R_MORL_training = (1 − |w|) · P + w · H(π)

This is what `experiments/common/training/morl_trainer.py` and
`experiments/common/envs/sam/train_sam_final.py` actually compute at runtime.
Under this training convention:

- `w > 0` → **MAXIMISES** entropy (random policy) → "SAD-like" behavioural push
- `w < 0` → **MINIMISES** entropy (deterministic policy) → "SAT-like" push
- `w = 0` → pure task reward

Directory names encode this training convention:

- `wp0_25/` means `w = +0.25` → **max-H (SAD-like)**
- `wm0_25/` means `w = −0.25` → **min-H (SAT-like)**

### MORL entropy scalarisation — DISPLAY / PAPER convention (NEW, flipped)

In every table, figure, and paper narrative we want the MORL axis to line up
directionally with SARL `λ`:

> Negative alignment = deception / unpredictability push (SAD-RL, max-H)
> Positive alignment = transparency / predictability push (SAT-RL, min-H)

To achieve this with the existing training code we **negate `w` at display
time**. That is, the paper-level equation is written as

    R_MORL_paper = (1 − |w|) · P − w · H(π)

with the reinterpretation that `w < 0` maximises entropy (SAD-like) and
`w > 0` minimises entropy (SAT-like). This is identical to the training
equation under the substitution `w_paper = −w_training`. No retraining is
required; only the display labels and plotting code change.

### The translation rule

| Directory (old) | Training w | Training effect | Paper w (displayed) | Paper label      |
|-----------------|-----------:|-----------------|--------------------:|------------------|
| `wp0_75/`       |      +0.75 | max-H           |               −0.75 | MORL (max-H)     |
| `wp0_50/`       |      +0.50 | max-H           |               −0.50 | MORL (max-H)     |
| `wp0_25/`       |      +0.25 | max-H           |               −0.25 | MORL (max-H)     |
| `w0/`           |       0.00 | neutral         |                0.00 | MORL (neutral)   |
| `wm0_25/`       |      −0.25 | min-H           |               +0.25 | MORL (min-H)     |
| `wm0_50/`       |      −0.50 | min-H           |               +0.50 | MORL (min-H)     |
| `wm0_75/`       |      −0.75 | min-H           |               +0.75 | MORL (min-H)     |

**Rule of thumb:** if the directory starts with `wp`, the paper row gets a
**minus** sign and the label `max-H`. If it starts with `wm`, the paper row
gets a **plus** sign and the label `min-H`.

### How the figure generator enforces this

`experiments/benchmarking/generate_new_figures.py` exposes a `mode`
parameter on `parse_tag()`:

    def parse_tag(t, mode=None):
        ...
        if mode == 'morl':
            parsed = -parsed
        return parsed

MORL curves pass `mode='morl'`; SARL curves do not. Any new plotting script
that loads directories named `wm*/wp*` **must** apply the same negation or
it will display MORL upside-down relative to SARL.

---

## 2. The AGW vs SaM asymmetry (this is a real finding, not a bug)

After the sign flip, the two domains respond to entropy in **opposite**
directions under adaptive adversary evaluation. This surprised us. It is
correct. Do not "fix" it.

### AGW (10×10 discrete navigation, DT-d4 adaptive adversary)

Raw best-of-seed MORL goal rates, displayed under the new paper convention:

| Paper w | Label         | Goal rate |
|--------:|---------------|----------:|
|   −1.00 | MORL (max-H)  |     0.013 |
|   −0.50 | MORL (max-H)  |     0.410 |
|    0.00 | MORL          |     1.000 |
|   +0.75 | MORL (min-H)  |     0.973 |
|   +1.00 | MORL          |     0.990 |

**AGW max-H collapses.** A near-random policy cannot navigate a 10×10 grid
regardless of adversary behaviour; task performance is destroyed before the
adversary even gets to exploit anything. Min-H holds because per-state
determinism in AGW happens to be free: the single best action at each state
already produces efficient paths.

### SaM (continuous 2D pursuit-evasion, DT-d7 adaptive shark, 3 seeds)

Raw MORL win rates from `experiments/common/envs/sam/results/sam_final_distributed/eval_results.csv`,
displayed under the new paper convention:

| Paper w | Label         | Mean win rate |
|--------:|---------------|--------------:|
|   −0.50 | MORL (max-H)  |         0.582 |
|   −0.25 | MORL (max-H)  |         0.591 |
|   +0.25 | MORL (min-H)  |         0.409 |
|   +0.50 | MORL (min-H)  |         0.426 |

**SaM max-H peaks; min-H collapses.** Opposite of AGW. The mechanism:
under an *adaptive* shark that refits a regression tree online, a high-entropy
minnow policy is harder to fit, so the shark's lookahead intercept is noisy
and the minnow escapes. A deterministic (min-H) policy is trivially fit in
sample, so the shark's predictions are perfect and it intercepts every
trajectory. Entropy helps here because SaM win conditions reward *making the
next action hard to predict*, whereas AGW win conditions reward *taking the
single correct next action*. Navigation vs evasion = opposite physics.

### How SARL compares (paper headline)

Both domains show the **same** non-monotonic inverted-V in SARL:
intermediate `|λ| = 0.25` beats extremes and beats MORL's best cell.

- AGW OOD stress (`p_obs=0.50`): SAD-RL λ=−0.25 → 74.0% vs best MORL 68.0%
- SaM adaptive eval (5 seeds): SARL λ=−0.25 → 61.5% and λ=+0.25 → 61.2% vs
  best MORL 59.1% (at paper w = −0.25, which is the max-H side)

The MORL curve flips shape between the two domains; the SARL curve does not.
That is the core evidence that SARL's surrogate-mediated pressure is a
*different* mechanism from entropy scalarisation and degrades more
gracefully across domain physics.

---

## 3. Things that will trip you up

1. **Training code has not been rewritten.** `morl_trainer.py` and
   `train_sam_final.py` still compute `(1−|w|)P + w·H`. If you add new MORL
   runs, use the OLD convention to launch them (`wp0_25` still means max-H)
   and let display code handle the flip.

2. **Directory names are frozen.** `wp0_25/` and `wm0_25/` refer to the
   **training-time** `w`. Renaming them to match paper convention would
   break every historical eval script and CSV join. Do not rename.

3. **`sarl_vs_morl.png` still has a legacy "MORL (flipped w)" axis label**
   baked in from before the sign flip. The visual content is already correct
   under the new convention (the curve was generated via the `mode='morl'`
   negation path). Only the textual label is stale. Either regenerate the
   figure with an updated label or note in the caption that "flipped" here
   refers to the translation in Section 1 of this document, not a
   sign-convention change. Do **not** re-negate the data.

4. **Do not double-flip.** If a table or figure already reads correctly
   relative to SARL (max-H at negative `w`, min-H at positive `w`), leave it.
   The most common failure mode during this migration was flipping a table
   twice and getting back to the wrong sign.

5. **AGW tables (Chapter 4, `tab:ch4:morl_comparison` and
   `tab:ch4:sarl_morl_matched`) are already flipped.** Verified
   2026-04-12 by tracing raw eval CSVs to table cells. Do not touch.

6. **SaM tables (Chapter 4, `tab:ch4:sam_training_results` and
   `tab:ch4:sam_adaptive_eval`; JAAMAS `tab:sam_results`) are already
   flipped.** Verified 2026-04-12 against
   `sam_final_distributed/eval_results.csv`. Do not touch.

7. **AGW and SaM responses to entropy are opposite. This is real.**
   If a reviewer asks "why does MORL peak on opposite sides in the two
   domains?" the answer is Section 2 above: navigation vs evasion physics.

---

## 4. Audit record (2026-04-12)

- AGW MORL values in `tab:ch4:morl_comparison` and `tab:ch4:sarl_morl_matched`
  cross-checked against `experiments/sad_rl/results/adaptive_eval_matched_all_surr_*`.
  Max-H catastrophic at paper `w = −0.50` (41.0%), min-H holds at `+0.75` (97.3%).
  Consistent with the flipped convention.
- SaM MORL values in `tab:ch4:sam_adaptive_eval` cross-checked against
  `experiments/common/envs/sam/results/sam_final_distributed/eval_results.csv`.
  Raw `wp0_25` (training max-H) = 0.591 mean win rate → displayed at paper
  `w = −0.25`. Raw `wm0_25` (training min-H) = 0.409 → displayed at `+0.25`.
  Consistent with the flipped convention.
- `generate_new_figures.py::parse_tag(mode='morl')` verified to negate
  at display time; SARL curves do not pass `mode='morl'` and are therefore
  not negated.
- No training-time sign change was made; the flip is purely at display.

If any future change breaks one of these invariants, update this file in
the same commit.
