"""Generate camera-ready appendix figures for the ALA 2026 SARL paper.

Outputs:
- images/appendix_depth_ablation.png  (Appendix B: dt_d2/d4/d8 overlay)
- images/appendix_curriculum.png      (Appendix C: curriculum vs direct)

Run from repo root:  python "papers/ALA 2026/generate_camera_ready_figs.py"
"""
from pathlib import Path
import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
IMAGES = Path(__file__).resolve().parent / "images"

EVAL_MATCHED = REPO / "experiments/sad_rl/results/adaptive_eval_matched_all_surr_20260403_231829/eval_results.csv"
EVAL_CURRICULUM = REPO / "experiments/sad_rl/results/adaptive_eval_curriculum_obs50/all_results.csv"


def load_matched():
    rows = list(csv.DictReader(open(EVAL_MATCHED)))
    out = defaultdict(list)  # (surrogate, lambda) -> list of seed goal_rates
    for r in rows:
        out[(r["surrogate"], float(r["lambda"]))].append(float(r["goal_rate"]))
    return out


def aggregate_per_lambda(matched, surrogate):
    pairs = sorted(k for k in matched if k[0] == surrogate)
    lams = [k[1] for k in pairs]
    means = [np.mean(matched[k]) for k in pairs]
    stds = [np.std(matched[k], ddof=1) if len(matched[k]) > 1 else 0.0 for k in pairs]
    n = [len(matched[k]) for k in pairs]
    ci = [1.96 * s / max(np.sqrt(ni), 1.0) for s, ni in zip(stds, n)]
    return np.array(lams), np.array(means), np.array(ci)


def fig_depth_ablation():
    matched = load_matched()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    styles = {
        "dt_d2": ("o-", "tab:blue", "DT depth 2"),
        "dt_d4": ("s-", "tab:orange", "DT depth 4 (main)"),
        "dt_d8": ("^-", "tab:green", "DT depth 8"),
    }
    for surr, (mk, color, label) in styles.items():
        lams, means, ci = aggregate_per_lambda(matched, surr)
        ax.errorbar(lams, means * 100, yerr=ci * 100, fmt=mk, color=color,
                    label=label, capsize=3, lw=1.5, ms=5)
    ax.axvline(0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel(r"Surrogate weight $\lambda$")
    ax.set_ylabel("Adaptive-eval goal rate (%)")
    ax.set_title("Robustness across decision-tree surrogate depths")
    ax.legend(loc="lower center", frameon=False, fontsize=8)
    ax.set_ylim(-5, 100)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = IMAGES / "appendix_depth_ablation.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def load_curriculum():
    rows = list(csv.DictReader(open(EVAL_CURRICULUM)))
    last_window = 50  # final 50 episodes per seed
    per_run = defaultdict(list)  # (cond, seed) -> list of (ep, goal)
    for r in rows:
        per_run[(r["condition"], int(r["seed"]))].append(
            (int(r["episode"]), int(r["goal_reached"]))
        )
    summary = defaultdict(list)  # cond -> list of seed-level final goal rates
    for (cond, seed), data in per_run.items():
        data.sort()
        tail = data[-last_window:]
        gr = sum(g for _, g in tail) / len(tail)
        summary[cond].append(gr)
    return summary


def parse_curriculum_lambda(cond):
    # curriculum_lamm0_25 -> -0.25 ; curriculum_lamp0_75 -> +0.75
    tag = cond.replace("curriculum_lam", "")
    sign = -1.0 if tag.startswith("m") else +1.0
    digits = tag[1:].replace("_", ".")
    return sign * float(digits)


def fig_curriculum():
    matched = load_matched()
    curr = load_curriculum()

    # curriculum line from curriculum_obs50 file
    curr_pts = []
    for cond, vals in curr.items():
        if not cond.startswith("curriculum_lam"):
            continue
        lam = parse_curriculum_lambda(cond)
        curr_pts.append((lam, np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0, len(vals)))
    curr_pts.sort()
    cl, cm, cs, cn = zip(*curr_pts)
    cl = np.array(cl); cm = np.array(cm); cci = 1.96 * np.array(cs) / np.sqrt(np.maximum(cn, 1))

    # direct-training line from matched_all_surr eval (dt_d4)
    dl, dm, dci = aggregate_per_lambda(matched, "dt_d4")

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.errorbar(dl, dm * 100, yerr=dci * 100, fmt="o-", color="tab:gray",
                label=r"Direct training (fixed $\lambda$)", capsize=3, lw=1.5, ms=5)
    ax.errorbar(cl, cm * 100, yerr=cci * 100, fmt="s-", color="tab:red",
                label=r"Curriculum: 0$\to\lambda$", capsize=3, lw=1.5, ms=5)
    ax.axvline(0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel(r"Target surrogate weight $\lambda$")
    ax.set_ylabel("Adaptive-eval goal rate (%)")
    ax.set_title(r"Curriculum vs direct training (dt\_d4 surrogate)")
    ax.legend(loc="upper center", frameon=False, fontsize=8)
    ax.set_ylim(-5, 100)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = IMAGES / "appendix_curriculum.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    fig_depth_ablation()
    fig_curriculum()
