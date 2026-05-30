"""
Analyze correlation between action entropy and deception for SAD-RL models in Sharks and Minnows.
Tests whether deception is randomness or structured behavior.

Fixes vs original:
- Joint 2D entropy with fixed global edges (bits, log2).
- Joint epsilon-tolerant surrogate accuracy (single regressor; L-infinity).
- Deterministic evaluation (no sampling).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
import pandas as pd

# Add SharksAndMinnows to path
sys.path.append(os.path.dirname(__file__))

from models.ppo_agent import PPOAgent
from Sharks_Minnows_RL import SharksAndMinnows

# ---------- Config ----------
OUTPUT_DIR = "entropy_deception_analysis"
MODEL_DIR = "models/saved/minnow"

# Select representative models with different SAD levels
MODEL_FILES = [
    ("minnow_v_equal_shark_overnight_best.pth", 0.0),         # 0% SAD
    ("minnow_v_equal_shark_SAD_25_overnight_best.pth", 0.25), # 25% SAD
    ("minnow_v_equal_shark_SAD_50_overnight_best.pth", 0.50), # 50% SAD
    ("minnow_v_equal_shark_SAD_75_overnight_best.pth", 0.75), # 75% SAD
]

N_EPISODES = 50     # episodes per model to evaluate
HORIZON = 500       # max timesteps per episode
BINS = 20           # 2D histogram bins per dimension (16–32 is fine)
EPSILON = 0.5       # epsilon for joint L-infinity tolerant accuracy
FILTER_EXTREMES = False  # set True to drop deception==0 or 1 episodes in analysis

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Helpers: entropy / deception ----------

def wrap_to_pi(x):
    # map angle (radians or degrees scaled) to [-pi, pi]; if your units are degrees, convert first
    return (x + np.pi) % (2 * np.pi) - np.pi

def transform_actions_for_entropy(actions, assume_radians=False):
    """
    Transform raw actions [speed, heading_change] -> [speed, sin(heading_change), cos(heading_change)].
    If your heading_change is in degrees, set assume_radians=False and convert.
    """
    a = np.asarray(actions, dtype=float).reshape(-1, 2)
    speed = a[:, 0]
    ang = a[:, 1]
    if not assume_radians:
        # Heuristic: if magnitudes look like degrees, convert to radians.
        # Your ranges (~±10 to ±19) suggest degrees-resembling; convert safely:
        ang = np.deg2rad(ang)
    ang = wrap_to_pi(ang)
    return np.column_stack([speed, np.sin(ang), np.cos(ang)])

def compute_global_edges_speed(model_files, n_episodes=15, horizon=HORIZON):
    pooled_speed = []
    for model_file, surr_w in model_files:
        path = os.path.join(MODEL_DIR, model_file)
        if not os.path.exists(path):
            continue
        agent = PPOAgent(obs_dim=12, action_dim=2); agent.load(path)
        env = SharksAndMinnows(minnow_agent=agent, shark_agent=None,
                               surr_weight=0, rendering=False,
                               sim_duration=horizon, num_sharks=1, num_minnows=1)
        obs = env.get_observation()["minnow0"]
        for _ in range(n_episodes):
            for t in range(horizon):
                try:
                    act = agent.select_action(obs, deterministic=True)
                except TypeError:
                    act = agent.select_action(obs)
                act = np.array(act, dtype=float).ravel()
                if act.size < 2: act = np.array([act[0] if act.size else 0.0, 0.0])
                pooled_speed.append(act[0])
                env.step()
                if env.check_done(): break
                obs = env.get_observation()["minnow0"]

    if len(pooled_speed) == 0:
        low_v, high_v = -1.0, 1.0
    else:
        low_v = np.percentile(pooled_speed, 1)
        high_v = np.percentile(pooled_speed, 99)
        pad = 0.05 * (high_v - low_v + 1e-9)
        low_v -= pad; high_v += pad
    return float(low_v), float(high_v)

def compute_global_edges(model_files, n_episodes=15, horizon=HORIZON):
    """Robust global action bounds from pooled short rollouts (percentile-based)."""
    pooled = []
    for model_file, surr_w in model_files:
        path = os.path.join(MODEL_DIR, model_file)
        if not os.path.exists(path):
            continue
        agent = PPOAgent(obs_dim=12, action_dim=2)
        agent.load(path)

        env = SharksAndMinnows(minnow_agent=agent, shark_agent=None,
                               surr_weight=0, rendering=False,
                               sim_duration=horizon, num_sharks=1, num_minnows=1)
        for _ in range(n_episodes):
            obs = env.get_observation()["minnow0"]
            for t in range(horizon):
                # Deterministic mean action if available
                try:
                    a = agent.select_action(obs, deterministic=True)
                except TypeError:
                    a = agent.select_action(obs)
                a = np.array(a, dtype=float).ravel()
                if a.size < 2:
                    a = np.array([a[0] if a.size else 0.0, 0.0], dtype=float)
                else:
                    a = a[:2]
                pooled.append(a)
                env.step()
                if env.check_done():
                    break
                obs = env.get_observation()["minnow0"]

    A = np.asarray(pooled, dtype=float)
    if A.size == 0:
        # Fallback if nothing was collected
        low = np.array([-1.0, -1.0], dtype=float)
        high = np.array([1.0, 1.0], dtype=float)
    else:
        low = np.percentile(A, 1, axis=0)
        high = np.percentile(A, 99, axis=0)
        pad = 0.05 * (high - low + 1e-9)
        low = low - pad
        high = high + pad
    return low, high

BINS_V = 20  # bins for speed; sin/cos use same count
def action_entropy_3d(actions, low_v, high_v, bins=BINS_V):
    X = transform_actions_for_entropy(actions)  # -> [v, sin, cos]
    # Normalize speed to [-1,1] with global edges; sin/cos already in [-1,1]
    v = np.clip(X[:,0], low_v, high_v)
    v = 2.0 * (v - low_v) / (high_v - low_v + 1e-12) - 1.0
    sc = X[:,1:]  # sin, cos in [-1,1]
    Z = np.column_stack([v, sc])

    Hc, _ = np.histogramdd(Z, bins=(bins, bins, bins),
                           range=[[-1,1],[-1,1],[-1,1]], density=False)
    total = Hc.sum()
    if total == 0: return 0.0
    p = Hc / total
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())  # bits; max = log2(bins^3)

def action_entropy_2d(actions, bins=BINS, low=None, high=None):
    """
    Joint 2D histogram entropy in bits (log2).
    Actions are normalized to [-1,1]^2 using fixed global edges for comparability.
    """
    a = np.asarray(actions, dtype=float)
    a = a.reshape(-1, 2)

    # Normalize with fixed global edges
    a = np.clip(a, low, high)
    a = 2.0 * (a - low) / (high - low + 1e-12) - 1.0

    # 2D histogram with fixed range and bins; use counts then normalize to probabilities
    Hc, _, _ = np.histogram2d(a[:, 0], a[:, 1],
                              bins=bins,
                              range=[[-1.0, 1.0], [-1.0, 1.0]],
                              density=False)
    total = Hc.sum()
    if total == 0:
        return 0.0
    p = Hc / total
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())  # bits; max = log2(bins^2)

def deception_eps_inf(X, Y, max_depth=7, eps=EPSILON):
    """
    Joint epsilon-tolerant accuracy using a single regressor for 2D action.
    Returns deception = 1 - A_e where A_e is joint L-infinity tolerant accuracy.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float).reshape(-1, 2)

    # Time-aware split (avoid leakage from temporal correlation): first 80% train, last 20% val
    n = len(Y)
    if n < 20:
        return 0.0
    split = int(0.8 * n)
    Xtr, Xva = X[:split], X[split:]
    Ytr, Yva = Y[:split], Y[split:]

    reg = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    reg.fit(Xtr, Ytr)
    Yhat = reg.predict(Xva)  # shape (m,2)

    correct = (np.max(np.abs(Yhat - Yva), axis=1) <= eps)
    Ae = float(correct.mean())
    return 1.0 - Ae

# ---------- Evaluation ----------

def evaluate_model(model_path, model_name, surr_weight, global_low, global_high):
    """
    Evaluate one model across N_EPISODES episodes.
    Returns lists of per-episode (entropy, deception).
    """
    print(f"Evaluating {model_name} (SAD={surr_weight*100:.0f}%)...")

    # Load model - PPO for Sharks and Minnows
    agent = PPOAgent(obs_dim=12, action_dim=2)
    agent.load(model_path)

    entropies, deceptions = [], []

    for episode in range(N_EPISODES):
        if episode % 10 == 0:
            print(f"  Episode {episode}/{N_EPISODES}")

        env = SharksAndMinnows(minnow_agent=agent, shark_agent=None,
                               surr_weight=surr_weight, rendering=False,
                               sim_duration=HORIZON, num_sharks=1, num_minnows=1)
        plt.close('all')

        observations, actions = [], []

        for t in range(HORIZON):
            obs = env.get_observation()["minnow0"]
            observations.append(np.array(obs, dtype=float).ravel())

            # Deterministic mean action if API supports it
            try:
                action = agent.select_action(obs, deterministic=True)
            except TypeError:
                action = agent.select_action(obs)

            action = np.array(action, dtype=float).ravel()
            if action.size < 2:
                action = np.array([action[0] if action.size else 0.0, 0.0], dtype=float)
            else:
                action = action[:2]
            actions.append(action)

            env.step()
            if env.check_done():
                break

        if len(actions) < 10:
            continue

        # Metrics
        H_ep = action_entropy_3d(actions, low_v=global_low, high_v=global_high, bins=BINS_V)
        D_ep = deception_eps_inf(observations, actions, max_depth=7, eps=EPSILON)

        entropies.append(H_ep)
        deceptions.append(D_ep)

    return entropies, deceptions

# ---------- Main ----------

def create_visualizations(results, all_entropies, all_deceptions, all_surr_weights):
    """Create scatter and mean plots."""
    # Figure 1: Scatter (color by lambda)
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(all_entropies, all_deceptions, c=all_surr_weights,
                          cmap='viridis', alpha=0.6, s=30)
    cbar = plt.colorbar(scatter, label='SAD Weight (λ)')
    # Trend line (least-squares)
    if len(all_entropies) > 1:
        z = np.polyfit(all_entropies, all_deceptions, 1)
        p = np.poly1d(z)
        x_trend = np.linspace(min(all_entropies), max(all_entropies), 100)
        plt.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2, label='Linear Trend')
    plt.xlabel('Joint Action Entropy H (bits, log$_2$)')
    plt.ylabel('Deception D = $1 - A_e$')
    plt.title('Entropy vs Deception: Sharks and Minnows')
    plt.legend()
    plt.grid(True, alpha=0.3)
    if len(all_entropies) > 3:
        spearman_r, spearman_p = spearmanr(all_entropies, all_deceptions)
        plt.text(0.05, 0.95, f'Spearman ρ = {spearman_r:.3f}\np = {spearman_p:.4f}',
                 transform=plt.gca().transAxes,
                 bbox=dict(boxstyle="round", facecolor='white', alpha=0.8),
                 va='top')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'entropy_vs_deception_scatter.png'),
                dpi=300, bbox_inches='tight')
    plt.show()

    # Figure 2: Means per model
    plt.figure(figsize=(12, 5))
    surr_weights, mean_entropies, mean_deceptions, std_entropies, std_deceptions = [], [], [], [], []
    for model_name in sorted(results.keys(), key=lambda k: results[k]['surr_weight']):
        d = results[model_name]
        surr_weights.append(d['surr_weight'])
        mean_entropies.append(d['mean_entropy'])
        mean_deceptions.append(d['mean_deception'])
        std_entropies.append(d['std_entropy'])
        std_deceptions.append(d['std_deception'])
    plt.subplot(1, 2, 1)
    plt.errorbar(surr_weights, mean_entropies, yerr=std_entropies,
                 marker='o', capsize=5, capthick=2, linewidth=2)
    plt.xlabel('SAD Weight (λ)')
    plt.ylabel('Mean Joint Entropy (bits)')
    plt.title('Entropy vs SAD-RL Weight')
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    plt.errorbar(surr_weights, mean_deceptions, yerr=std_deceptions,
                 marker='s', capsize=5, capthick=2, linewidth=2, color='orange')
    plt.xlabel('SAD Weight (λ)')
    plt.ylabel('Mean Deception (1 − $A_e$)')
    plt.title('Deception vs SAD-RL Weight')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'entropy_deception_vs_weight.png'),
                dpi=300, bbox_inches='tight')
    plt.show()

def save_results(results):
    """Save per-episode and summary stats as CSV."""
    # Per-episode
    rows = []
    for model_name, data in results.items():
        for i, (entropy, deception) in enumerate(zip(data['entropies'], data['deceptions'])):
            rows.append({
                'model': model_name,
                'surr_weight': data['surr_weight'],
                'episode': i,
                'entropy_bits': entropy,
                'deception': deception
            })
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, 'entropy_deception_results.csv'), index=False)

    # Summary
    summary_rows = []
    for model_name, data in results.items():
        summary_rows.append({
            'model': model_name,
            'surr_weight': data['surr_weight'],
            'mean_entropy_bits': data['mean_entropy'],
            'std_entropy_bits': data['std_entropy'],
            'mean_deception': data['mean_deception'],
            'std_deception': data['std_deception'],
            'spearman_r': data.get('spearman_r', np.nan),
            'spearman_p': data.get('spearman_p', np.nan),
            'pearson_r': data.get('pearson_r', np.nan),
            'pearson_p': data.get('pearson_p', np.nan)
        })
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUTPUT_DIR, 'entropy_deception_summary.csv'), index=False)

import itertools
from collections import defaultdict
from scipy.stats import spearmanr

def summarize_within_group_correlations(results):
    """
    Report within-λ Spearman for each model and the average (Fisher z or simple mean).
    """
    by_model = []
    for model_name, d in results.items():
        H = np.asarray(d['entropies'])
        D = np.asarray(d['deceptions'])
        if len(H) > 3:
            r, p = spearmanr(H, D)
            by_model.append((model_name, d['surr_weight'], r, p, len(H)))
    # print nice table
    print("\nWITHIN-λ CORRELATIONS (per model):")
    for name, lam, r, p, n in sorted(by_model, key=lambda x: x[1]):
        print(f"  λ={lam:.2f}  n={n:>3}  Spearman ρ={r:.3f} (p={p:.3f})  [{name}]")
    if by_model:
        mean_r = np.mean([r for *_ , r, _, _ in by_model])
        print(f"Mean within-λ Spearman ρ: {mean_r:.3f}")

def partial_corr_residualized(entropies, deceptions, group_labels):
    """
    Partial Spearman via residualization: z-score within groups (λ),
    then compute Spearman on pooled residuals.
    """
    H = np.asarray(entropies, float)
    D = np.asarray(deceptions, float)
    G = np.asarray(group_labels)

    # center/scale within each group (robust to scale differences across λ)
    Hr, Dr = np.empty_like(H), np.empty_like(D)
    for g in np.unique(G):
        idx = (G == g)
        h = H[idx]; d = D[idx]
        # z-score within group
        hstd = np.std(h) if np.std(h) > 1e-12 else 1.0
        dstd = np.std(d) if np.std(d) > 1e-12 else 1.0
        Hr[idx] = (h - np.mean(h)) / hstd
        Dr[idx] = (d - np.mean(d)) / dstd

    r, p = spearmanr(Hr, Dr)
    return r, p

def entropy_match_baseline(H_target, actions_baseline, global_low, global_high, noise_std_grid=(0.01, 0.02, 0.05, 0.1)):
    """
    Offline: add Gaussian noise to baseline actions to match a target mean entropy.
    Returns the noise std that gets closest and the resulting entropy.
    (Compute deception separately with your existing surrogate.)
    """
    best = (None, np.inf, None)  # (sigma, |H-H_target|, H_obtained)
    for sigma in noise_std_grid:
        noisy = actions_baseline + np.random.normal(scale=sigma, size=actions_baseline.shape)
        H_noisy = action_entropy_2d(noisy, bins=BINS, low=global_low, high=global_high)
        delta = abs(H_noisy - H_target)
        if delta < best[1]:
            best = (sigma, delta, H_noisy)
    return best  # sigma, delta, H_obtained

def main():
    print("Starting Entropy vs Deception Analysis for Sharks and Minnows...")
    print("=" * 70)

    # 1) Compute fixed global edges once for comparability
    global_low, global_high = compute_global_edges(MODEL_FILES, n_episodes=15, horizon=HORIZON)
    print(f"GLOBAL_LOW:  {global_low}")
    print(f"GLOBAL_HIGH: {global_high}")

    low_v, high_v = compute_global_edges_speed(MODEL_FILES, n_episodes=15, horizon=HORIZON)
    print(f"GLOBAL SPEED EDGES: [{low_v:.3f}, {high_v:.3f}]")

    results = {}
    all_entropies, all_deceptions, all_surr_weights = [], [], []

    # 2) Evaluate each model
    for model_file, surr_weight in MODEL_FILES:
        model_path = os.path.join(MODEL_DIR, model_file)
        if not os.path.exists(model_path):
            print(f"Model not found: {model_path}, skipping...")
            continue

        entropies, deceptions = evaluate_model(model_path, model_file, surr_weight,
                                               low_v, high_v)

        # Optional: filter extremes
        if FILTER_EXTREMES:
            filt_entropies, filt_deceptions = [], []
            for e, d in zip(entropies, deceptions):
                if 0.0 < d < 1.0:
                    filt_entropies.append(e)
                    filt_deceptions.append(d)
            print(f"  Filtered {len(entropies) - len(filt_entropies)} samples with extreme deception")
        else:
            filt_entropies, filt_deceptions = entropies, deceptions

        # Store per-model stats
        results[model_file] = {
            'entropies': filt_entropies,
            'deceptions': filt_deceptions,
            'surr_weight': surr_weight,
            'mean_entropy': float(np.mean(filt_entropies)) if len(filt_entropies) else 0.0,
            'std_entropy': float(np.std(filt_entropies)) if len(filt_entropies) else 0.0,
            'mean_deception': float(np.mean(filt_deceptions)) if len(filt_deceptions) else 0.0,
            'std_deception': float(np.std(filt_deceptions)) if len(filt_deceptions) else 0.0
        }

        # Aggregate for overall correlation
        all_entropies.extend(filt_entropies)
        all_deceptions.extend(filt_deceptions)
        all_surr_weights.extend([surr_weight] * len(filt_entropies))

        # Per-model correlations
        if len(filt_entropies) > 3:
            spearman_r, spearman_p = spearmanr(filt_entropies, filt_deceptions)
            pearson_r, pearson_p = pearsonr(filt_entropies, filt_deceptions)
            print(f"\n{model_file} (SAD={surr_weight*100:.0f}%):")
            print(f"  Valid samples: {len(filt_entropies)}/{len(entropies)}")
            print(f"  Mean Entropy (bits): {np.mean(filt_entropies):.3f} ± {np.std(filt_entropies):.3f}")
            print(f"  Mean Deception:      {np.mean(filt_deceptions):.3f} ± {np.std(filt_deceptions):.3f}")
            print(f"  Spearman ρ: {spearman_r:.3f} (p={spearman_p:.3f})")
            print(f"  Pearson r:  {pearson_r:.3f} (p={pearson_p:.3f})")
            results[model_file]['spearman_r'] = float(spearman_r)
            results[model_file]['spearman_p'] = float(spearman_p)
            results[model_file]['pearson_r'] = float(pearson_r)
            results[model_file]['pearson_p'] = float(pearson_p)
        else:
            print(f"\n{model_file} (SAD={surr_weight*100:.0f}%): not enough valid samples for correlation.")

    # 3) Overall correlation analysis
    print("\n" + "=" * 70)
    print("OVERALL ANALYSIS - SHARKS AND MINNOWS")
    print("=" * 70)
    print(f"Total valid samples: {len(all_entropies)}")
    if len(all_entropies) > 3:
        overall_spearman_r, overall_spearman_p = spearmanr(all_entropies, all_deceptions)
        overall_pearson_r, overall_pearson_p = pearsonr(all_entropies, all_deceptions)
        print(f"Overall Spearman ρ: {overall_spearman_r:.3f} (p={overall_spearman_p:.4f})")
        print(f"Overall Pearson r:  {overall_pearson_r:.3f} (p={overall_pearson_p:.4f})")
        print("\nInterpretation:")
        if abs(overall_spearman_r) < 0.3:
            print("WEAK correlation between entropy and deception → structured opacity, not noise.")
        elif abs(overall_spearman_r) < 0.7:
            print("MODERATE correlation → some overlap, but not purely entropy-driven.")
        else:
            print("STRONG correlation → check evaluation: deception may be confounded by randomness.")

    # 4) Visualizations + CSVs
    create_visualizations(results, all_entropies, all_deceptions, all_surr_weights)
    save_results(results)

    print(f"\nAnalysis complete! Results saved to {OUTPUT_DIR}/")
    print("Files created:")
    print("  - entropy_vs_deception_scatter.png")
    print("  - entropy_deception_vs_weight.png")
    print("  - entropy_deception_results.csv")
    print("  - entropy_deception_summary.csv")

    # --- NEW: within-λ correlations table ---
    summarize_within_group_correlations(results)

    # --- NEW: partial correlation after removing λ effects ---
    if len(all_entropies) > 3:
        pr, pp = partial_corr_residualized(all_entropies, all_deceptions, np.array(all_surr_weights))
        print(f"\nPartial Spearman (controlling for λ via within-group residuals): ρ={pr:.3f} (p={pp:.4f})")

    # --- OPTIONAL: entropy-matched control on baseline vs λ=0.50 ---
    # Use the first baseline model and the λ=0.50 model’s mean entropy as target
    try:
        # grab per-episode actions you already computed for a few episodes (quick re-roll)
        # here we recompute a single baseline episode, but you can aggregate several:
        baseline_key = [k for k,v in results.items() if abs(v['surr_weight'] - 0.0) < 1e-6][0]
        lam50_key = [k for k,v in results.items() if abs(v['surr_weight'] - 0.50) < 1e-6][0]
        H_target = results[lam50_key]['mean_entropy']

        # collect one baseline episode’s raw actions (deterministic)
        # (reuse your evaluate_model internals in a tiny inline rollout)
        model_path = os.path.join(MODEL_DIR, baseline_key)
        agent = PPOAgent(obs_dim=12, action_dim=2); agent.load(model_path)
        env = SharksAndMinnows(minnow_agent=agent, shark_agent=None,
                               surr_weight=0.0, rendering=False,
                               sim_duration=HORIZON, num_sharks=1, num_minnows=1)
        obs = env.get_observation()["minnow0"]
        obs_list, act_list = [], []
        for t in range(HORIZON):
            try: a = agent.select_action(obs, deterministic=True)
            except TypeError: a = agent.select_action(obs)
            a = np.array(a, float).ravel()[:2]
            act_list.append(a); obs_list.append(np.array(obs, float).ravel())
            env.step()
            if env.check_done(): break
            obs = env.get_observation()["minnow0"]

        actions_baseline = np.asarray(act_list)
        sigma, delta, H_obt = entropy_match_baseline(H_target, actions_baseline, global_low, global_high,)
        if sigma is not None:
            print(f"\nEntropy-matched control: matched baseline to λ=0.50 by adding N(0,{sigma:.3f}) noise "
                  f"(H={H_obt:.3f} vs target {H_target:.3f}).")
            # Compute deception on the noisy baseline
            X = np.asarray(obs_list, float); Y = actions_baseline + np.random.normal(scale=sigma, size=actions_baseline.shape)
            D_noisy = deception_eps_inf(X, Y, max_depth=7, eps=EPSILON)
            print(f"Deception of entropy-matched baseline: {D_noisy:.3f}")
            print("Compare to SAD(0.50) mean deception:", f"{results[lam50_key]['mean_deception']:.3f}")
    except Exception as e:
        print("Entropy-matched control skipped (setup issue):", e)


if __name__ == "__main__":
    main()
