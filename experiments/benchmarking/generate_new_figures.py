"""Generate figures for the new Ch4 tables.

Outputs (written to dissertation/chapter4/images/):
  - sam_adaptive_eval.png           (SARL vs MORL vs vanilla curve)
  - sam_training_vs_eval.png        (two-panel, parallel to 25x25 scalability)
  - scalability_25x25_curves.png    (two-panel, training vs eval + degradation)
  - scalability_10x10_vs_25x25.png  (10x10 vs 25x25 overlay)

Run from repo root:
    python experiments/benchmarking/generate_new_figures.py
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
_IMG_DIR = os.path.join(_REPO_ROOT, 'dissertation', 'chapter4', 'images')
os.makedirs(_IMG_DIR, exist_ok=True)

# Consistent publication-quality style
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Figure 1 — SaM adaptive-shark eval (SARL vs MORL vs Vanilla)
# ---------------------------------------------------------------------------

def fig_sam_adaptive_eval():
    df = pd.read_csv(os.path.join(
        _REPO_ROOT,
        'experiments/common/envs/sam/results/sam_final_distributed/eval_results.csv'
    ))
    best = df[df['model'] == 'best'].copy()

    # Tag parser with sign handling. IMPORTANT: the SaM experiments were
    # trained under the OLD MORL convention where positive w meant maximize
    # entropy. The dissertation and JAAMAS now use a FLIPPED convention where
    # negative w is max-entropy (aligning with SARL's negative lambda = SAD).
    # We relabel MORL rows at plot time by negating the parsed w, so that
    # existing trained models are reused without retraining while the
    # displayed axis matches the new convention.
    def parse_tag(t, mode=None):
        if t == 'lam0':
            return 0.0
        if t.startswith('lam'):
            t = t[3:]
        elif t.startswith('w'):
            t = t[1:]
        s = -1 if t[0] == 'm' else 1
        parsed = s * float(t[1:].replace('_', '.'))
        if mode == 'morl':
            parsed = -parsed  # flip to aligned convention
        return parsed

    best['val'] = best.apply(lambda r: parse_tag(r['tag'], r['mode']), axis=1)

    sarl_raw = best[best['mode'] == 'sarl_curric_rand'].groupby('val').agg(
        mean=('win_rate_mean', 'mean'),
        std=('win_rate_mean', 'std'),
    ).reset_index().sort_values('val')
    morl = best[best['mode'] == 'morl'].groupby('val').agg(
        mean=('win_rate_mean', 'mean'),
        std=('win_rate_mean', 'std'),
    ).reset_index().sort_values('val')
    vanilla_mean = float(best[best['mode'] == 'vanilla']['win_rate_mean'].mean())
    vanilla_std = float(best[best['mode'] == 'vanilla']['win_rate_mean'].std())

    # Insert vanilla as the lambda=0 point in the SARL curve. Since vanilla
    # IS the lambda=0 special case of the SARL framework, it should appear as
    # a point on the connected SARL curve, not only as a dashed reference
    # line. The line also stays, to emphasize that it is simultaneously the
    # natural within-framework baseline.
    sarl = pd.concat([
        sarl_raw,
        pd.DataFrame([{'val': 0.0, 'mean': vanilla_mean, 'std': vanilla_std}]),
    ], ignore_index=True).sort_values('val').reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    # SARL curve (now includes lambda=0 vanilla point)
    ax.errorbar(sarl['val'], 100 * sarl['mean'], yerr=100 * sarl['std'],
                fmt='o-', color='#d62728', capsize=4, linewidth=2.0,
                markersize=7, label=r'SARL curriculum (rand surr)')
    # MORL curve
    ax.errorbar(morl['val'], 100 * morl['mean'], yerr=100 * morl['std'],
                fmt='s--', color='#2ca02c', capsize=4, linewidth=2.0,
                markersize=7, label='MORL entropy scalarization')
    # Vanilla horizontal band and an annotated marker at lambda=0 showing
    # the vanilla point is also a SARL point
    ax.axhline(100 * vanilla_mean, color='#1f77b4', linestyle=':', linewidth=2.0,
               label=f'Vanilla PPO ($\\lambda=0$, {100*vanilla_mean:.1f}%)')
    ax.fill_between([-0.6, 0.6],
                    100 * (vanilla_mean - vanilla_std),
                    100 * (vanilla_mean + vanilla_std),
                    color='#1f77b4', alpha=0.15)
    # Highlight lambda=0 on the SARL curve with a filled circle
    ax.scatter([0.0], [100 * vanilla_mean], s=100, facecolor='#1f77b4',
               edgecolor='#d62728', linewidth=2.0, zorder=5)

    # Annotate SARL peak
    peak_row = sarl.iloc[sarl['mean'].idxmax()]
    ax.annotate(f'peak: {100*peak_row["mean"]:.1f}%',
                xy=(peak_row['val'], 100 * peak_row['mean']),
                xytext=(peak_row['val'] - 0.15, 100 * peak_row['mean'] + 6),
                arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2),
                fontsize=10, color='#d62728')

    ax.set_xlabel(r'Alignment parameter $\lambda$ (SARL) or weight $w$ (MORL)')
    ax.set_ylabel('Win rate vs adaptive shark (%)')
    ax.set_title(r'SaM adaptive-shark evaluation: SARL vs MORL vs Vanilla PPO')
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(20, 90)
    ax.legend(loc='lower center', framealpha=0.9)

    out = os.path.join(_IMG_DIR, 'sam_adaptive_eval.png')
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Figure 2 — AGW 25x25 scalability: training vs adaptive-eval curves
# ---------------------------------------------------------------------------

def _load_scalability_25x25():
    root = os.path.join(_REPO_ROOT, 'experiments/benchmarking/results/scalability_25x25')
    rows = []
    for csv in sorted(glob.glob(os.path.join(root, '**/train_log.csv'), recursive=True)):
        parts = csv.replace(os.sep, '/').split('/')
        lam_tag = next(p for p in parts if p.startswith('lam'))
        seed = int(next(p for p in parts if p.startswith('seed_')).split('_')[1])
        sign = -1 if lam_tag[3] == 'm' else 1
        lam = sign * float(lam_tag[4:].replace('_', '.'))
        df = pd.read_csv(csv)
        gr = df.tail(100)['goal_reached'].mean()
        rows.append((lam, seed, gr))
    train = pd.DataFrame(rows, columns=['lam', 'seed', 'train_pct'])

    eval_csv = sorted(glob.glob(os.path.join(
        _REPO_ROOT,
        'experiments/benchmarking/results/scalability_25x25_adaptive_eval_*/all_results.csv'
    )))[-1]
    ev = pd.read_csv(eval_csv)
    eval_agg = ev.groupby(['lam', 'seed']).agg(
        eval_pct=('goal_reached', 'mean'),
        surr_acc=('surr_accuracy', 'mean'),
    ).reset_index()

    merged = train.merge(eval_agg, on=['lam', 'seed']).sort_values(['lam', 'seed'])
    return merged


def fig_scalability_25x25_curves():
    merged = _load_scalability_25x25()
    by_lam = merged.groupby('lam').agg(
        train_mean=('train_pct', 'mean'),
        train_std=('train_pct', 'std'),
        eval_mean=('eval_pct', 'mean'),
        eval_std=('eval_pct', 'std'),
        surr_mean=('surr_acc', 'mean'),
        surr_std=('surr_acc', 'std'),
    ).reset_index().sort_values('lam')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)

    # Left: training and eval goal rate
    ax1.errorbar(by_lam['lam'], 100 * by_lam['train_mean'], yerr=100 * by_lam['train_std'],
                 fmt='o-', color='#1f77b4', capsize=4, linewidth=2.0, markersize=7,
                 label='Training goal rate')
    ax1.errorbar(by_lam['lam'], 100 * by_lam['eval_mean'], yerr=100 * by_lam['eval_std'],
                 fmt='s--', color='#d62728', capsize=4, linewidth=2.0, markersize=7,
                 label='Adaptive-eval goal rate')
    ax1.set_xlabel(r'Alignment parameter $\lambda$')
    ax1.set_ylabel('Goal rate (%)')
    ax1.set_title(r'AGW $25 \times 25$: training vs adaptive-adversary evaluation')
    ax1.legend(loc='lower center')
    ax1.set_ylim(-5, 105)

    # Right: drop magnitude (train - eval)
    drop_mean = 100 * (by_lam['train_mean'] - by_lam['eval_mean'])
    colors = ['#1f77b4' if x < -20 else ('#d62728' if x > -17 else '#888888')
              for x in -drop_mean.values]
    ax2.bar(by_lam['lam'], drop_mean, width=0.15, color=colors, edgecolor='black', linewidth=0.6)
    ax2.set_xlabel(r'Alignment parameter $\lambda$')
    ax2.set_ylabel('Train - Eval degradation (pp)')
    ax2.set_title(r'Exploitation under adaptive pressure')
    # Highlight the worst (vanilla) and best (+0.50) bars with annotations
    worst_idx = drop_mean.idxmax()
    best_idx = drop_mean[(drop_mean > 0)].idxmin()
    ax2.annotate(f'{drop_mean[worst_idx]:.1f}',
                 xy=(by_lam.loc[worst_idx, 'lam'], drop_mean[worst_idx]),
                 xytext=(by_lam.loc[worst_idx, 'lam'], drop_mean[worst_idx] + 1.5),
                 ha='center', fontsize=9, color='#1f77b4')
    ax2.annotate(f'{drop_mean[best_idx]:.1f}',
                 xy=(by_lam.loc[best_idx, 'lam'], drop_mean[best_idx]),
                 xytext=(by_lam.loc[best_idx, 'lam'], drop_mean[best_idx] + 1.5),
                 ha='center', fontsize=9, color='#d62728')
    ax2.set_ylim(-5, 35)

    fig.tight_layout()
    out = os.path.join(_IMG_DIR, 'scalability_25x25_curves.png')
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Figure 3 — 25x25 degradation vs 10x10 comparison
# ---------------------------------------------------------------------------

def fig_scalability_degradation_comparison():
    """Overlay 10x10 and 25x25 adaptive-eval curves to show how the absolute
    advantage attenuates while the degradation mechanism holds.

    The 10x10 numbers come from the existing Table tab:ch4:sarl_morl_matched
    (SAD-RL at p_obs=0.50 for the full spectrum; we extract them here as
    hard-coded constants since the raw CSVs span multiple historical runs
    and aren't worth re-aggregating for a single figure).
    """
    # Hard-coded from dissertation/chapter4/Chapter4.tex tab:ch4:sarl_morl_matched
    # (p_obs = 0.50 column, "Goal Rate" values)
    ten = {
        -1.00: 0.013, -0.75: 0.247, -0.50: 0.627, -0.25: 0.740,
        0.00: 0.667, 0.25: 0.667, 0.50: 0.653, 0.75: 0.560, 1.00: 0.253,
    }

    merged = _load_scalability_25x25()
    by_lam = merged.groupby('lam').agg(eval_mean=('eval_pct', 'mean')).reset_index().sort_values('lam')

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    lam10 = sorted(ten.keys())
    gr10 = [100 * ten[l] for l in lam10]
    ax.plot(lam10, gr10, 'o-', color='#1f77b4', linewidth=2.2, markersize=8,
            label=r'$10 \times 10$ baseline, $p_{obs}=0.5$')
    ax.plot(by_lam['lam'], 100 * by_lam['eval_mean'], 's--', color='#d62728',
            linewidth=2.2, markersize=8,
            label=r'$25 \times 25$ scalability, $p_{obs}=0.5$ (5 seeds)')
    ax.set_xlabel(r'Alignment parameter $\lambda$')
    ax.set_ylabel('Adaptive-eval goal rate (%)')
    ax.set_title(r'Scalability of the non-monotonic robustness finding: $10 \times 10$ vs $25 \times 25$')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-5, 90)
    ax.legend(loc='lower center')

    fig.tight_layout()
    out = os.path.join(_IMG_DIR, 'scalability_10x10_vs_25x25.png')
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def _load_sam_train_and_eval():
    """Return a DataFrame with one row per (mode, lambda) with train_pct,
    train_std, eval_pct, eval_std, n_train_seeds, n_eval_seeds."""
    # Training: final 100 episodes of train_log.csv
    root = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'sam', 'results',
                        'sam_final_distributed')
    train_rows = []
    for mode in ['sarl_curric_rand', 'morl', 'vanilla']:
        pattern = os.path.join(root, mode, '*', 'seed_*', 'train_log.csv')
        if mode == 'vanilla':
            pattern = os.path.join(root, 'vanilla', 'seed_*', 'train_log.csv')
        for csv in sorted(glob.glob(pattern)):
            parts = csv.replace(os.sep, '/').split('/')
            if mode == 'vanilla':
                val = 0.0
                seed = int(parts[-2].split('_')[1])
            else:
                tag = parts[-3]
                pre = 3 if tag.startswith('lam') else 1
                s = -1 if tag[pre] == 'm' else 1
                val = s * float(tag[pre + 1:].replace('_', '.'))
                seed = int(parts[-2].split('_')[1])
            df = pd.read_csv(csv)
            win_col = 'win' if 'win' in df.columns else df.columns[-1]
            wr = df.tail(100)[win_col].mean()
            train_rows.append((mode, val, seed, 100 * wr))
    train_df = pd.DataFrame(train_rows, columns=['mode', 'val', 'seed', 'train_pct'])
    train_summary = train_df.groupby(['mode', 'val']).agg(
        train_mean=('train_pct', 'mean'),
        train_std=('train_pct', 'std'),
        n_train=('seed', 'count'),
    ).reset_index()

    # Adaptive eval: eval_results.csv rows with model='best'
    eval_csv = os.path.join(root, 'eval_results.csv')
    eval_df = pd.read_csv(eval_csv)
    best = eval_df[eval_df['model'] == 'best'].copy()

    # See note in fig_sam_adaptive_eval: MORL rows are relabeled to the
    # flipped convention (negative w = max entropy = SAD-like) at display
    # time so existing trained models are reused as-is.
    def parse_tag(t, mode=None):
        if t == 'lam0':
            return 0.0
        if t.startswith('lam'):
            t = t[3:]
        elif t.startswith('w'):
            t = t[1:]
        s = -1 if t[0] == 'm' else 1
        parsed = s * float(t[1:].replace('_', '.'))
        if mode == 'morl':
            parsed = -parsed
        return parsed

    best['val'] = best.apply(lambda r: parse_tag(r['tag'], r['mode']), axis=1)
    eval_summary = best.groupby(['mode', 'val']).agg(
        eval_mean=('win_rate_mean', 'mean'),
        eval_std=('win_rate_mean', 'std'),
        n_eval=('seed', 'count'),
    ).reset_index()
    eval_summary['eval_mean'] = 100 * eval_summary['eval_mean']
    eval_summary['eval_std'] = 100 * eval_summary['eval_std']

    return train_summary.merge(eval_summary, on=['mode', 'val'], how='outer')


# ---------------------------------------------------------------------------
# Figure 4 — SaM training vs adaptive-eval curves (two panel, AGW-parallel)
# ---------------------------------------------------------------------------

def fig_sam_training_vs_eval():
    """Two-panel SaM figure paralleling fig_scalability_25x25_curves.

    Left: SARL training and adaptive-eval curves across lambda.
    Right: absolute train-to-eval degradation as a bar chart.

    Designed as a parallel to the AGW 25x25 figure so the dissertation
    reader can compare the two domains' training-vs-eval decoupling
    behaviour side by side.
    """
    merged = _load_sam_train_and_eval()
    sarl_raw = merged[merged['mode'] == 'sarl_curric_rand'].sort_values('val').reset_index(drop=True)
    vanilla = merged[merged['mode'] == 'vanilla']
    vanilla_train = float(vanilla['train_mean'].mean()) if len(vanilla) else 40.7
    vanilla_train_std = float(vanilla['train_std'].mean()) if len(vanilla) else 2.5
    vanilla_eval = float(vanilla['eval_mean'].mean()) if len(vanilla) else 52.7
    vanilla_eval_std = float(vanilla['eval_std'].mean()) if len(vanilla) else 9.4

    # Insert vanilla as the lambda=0 point in the SARL curves. Vanilla IS
    # the lambda=0 special case of the SARL framework, so it belongs as a
    # point on the connected SARL curve (both for training and eval).
    sarl = pd.concat([
        sarl_raw,
        pd.DataFrame([{
            'mode': 'sarl_curric_rand',
            'val': 0.0,
            'train_mean': vanilla_train, 'train_std': vanilla_train_std,
            'eval_mean': vanilla_eval, 'eval_std': vanilla_eval_std,
            'n_train': 0, 'n_eval': 0,
        }]),
    ], ignore_index=True).sort_values('val').reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)

    # Left panel: train and eval curves (now include lambda=0 vanilla)
    ax1.errorbar(sarl['val'], sarl['train_mean'], yerr=sarl['train_std'],
                 fmt='o-', color='#1f77b4', capsize=4, linewidth=2.0, markersize=7,
                 label='Training (vs static shark)')
    ax1.errorbar(sarl['val'], sarl['eval_mean'], yerr=sarl['eval_std'],
                 fmt='s--', color='#d62728', capsize=4, linewidth=2.0, markersize=7,
                 label='Adaptive eval (DT-d7 shark)')
    ax1.axhline(vanilla_train, color='#1f77b4', linestyle=':', alpha=0.5,
                label=f'Vanilla train ($\\lambda=0$, {vanilla_train:.1f}%)')
    ax1.axhline(vanilla_eval, color='#d62728', linestyle=':', alpha=0.5,
                label=f'Vanilla eval ($\\lambda=0$, {vanilla_eval:.1f}%)')
    # Highlight lambda=0 on both curves with filled markers to emphasize
    # that vanilla IS a SARL condition
    ax1.scatter([0.0], [vanilla_train], s=100, facecolor='white',
                edgecolor='#1f77b4', linewidth=2.0, zorder=5)
    ax1.scatter([0.0], [vanilla_eval], s=100, facecolor='white',
                edgecolor='#d62728', linewidth=2.0, zorder=5)
    ax1.set_xlabel(r'Alignment parameter $\lambda$')
    ax1.set_ylabel('Win rate (%)')
    ax1.set_title(r'SaM SARL curriculum: training vs adaptive-shark evaluation')
    ax1.legend(loc='lower center', fontsize=8, ncol=2, framealpha=0.9)
    ax1.set_ylim(0, 100)

    # Right panel: train-to-eval "degradation" (can be negative if eval > train)
    diff = sarl['train_mean'] - sarl['eval_mean']
    colors = ['#d62728' if x > 0 else '#2ca02c' for x in diff]
    ax2.bar(sarl['val'], diff, width=0.08, color=colors, edgecolor='black', linewidth=0.6)
    ax2.axhline(0, color='black', linewidth=0.6)
    for i, row in sarl.iterrows():
        d = row['train_mean'] - row['eval_mean']
        ax2.annotate(f'{d:+.1f}',
                     xy=(row['val'], d),
                     xytext=(row['val'], d + (1.5 if d >= 0 else -3.5)),
                     ha='center', fontsize=9,
                     color='#d62728' if d >= 0 else '#2ca02c')
    ax2.set_xlabel(r'Alignment parameter $\lambda$')
    ax2.set_ylabel('Train - Eval (pp)')
    ax2.set_title(r'Training-eval decoupling')
    ax2.set_ylim(-30, 30)

    fig.tight_layout()
    out = os.path.join(_IMG_DIR, 'sam_training_vs_eval.png')
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == '__main__':
    fig_sam_adaptive_eval()
    fig_sam_training_vs_eval()
    fig_scalability_25x25_curves()
    fig_scalability_degradation_comparison()
    print("Done.")
