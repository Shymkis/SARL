"""Eval all v4 randomized-surrogate models and save results to CSV."""
import sys, os, glob, csv, json
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(1, os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld'))
sys.path.insert(2, os.path.join(_REPO_ROOT, 'experiments'))

from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from experiments.common.agents.dqn import DQNAgent
from collections import defaultdict

EVAL_EPISODES = 200
base = os.path.join(_REPO_ROOT, 'experiments', 'benchmarking', 'results', 'rand_surr_v4')
out_csv = os.path.join(base, 'eval_results.csv')

# Find all models (both final and best)
model_dirs = sorted(glob.glob(os.path.join(base, '*', 'lam*', 'seed_*'))) + \
             sorted(glob.glob(os.path.join(base, 'vanilla', 'seed_*')))

results = []
total = 0
for md in model_dirs:
    for mt in ['best_model.pth', 'model.pth']:
        if os.path.exists(os.path.join(md, mt)):
            total += 1
print(f"Will evaluate {total} models x {EVAL_EPISODES} episodes each")

for md in model_dirs:
    parts = os.path.normpath(md).split(os.sep)
    mode_candidates = [p for p in parts if p in ['vanilla', 'curriculum_rand_surr', 'curriculum_dt_d4']]
    mode = mode_candidates[0] if mode_candidates else 'unknown'
    lam_parts = [p for p in parts if p.startswith('lam')]
    lam_tag = lam_parts[0] if lam_parts else 'lamp0_00'
    seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

    for model_type in ['best_model.pth', 'model.pth']:
        model_path = os.path.join(md, model_type)
        if not os.path.exists(model_path):
            continue

        model_label = 'best' if 'best' in model_type else 'final'
        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(model_path)
        agent.epsilon = 0.0

        adversary = AdaptiveAdversary()
        goal_rates, surr_accs = [], []

        for ep in range(EVAL_EPISODES):
            env = AdversarialGridWorld(
                grid_size=10, max_steps_per_episode=100,
                obstacle_probability=0.15,
                agent=agent, surr_weight=0.0,
                rendering=False, adversary_mode='adaptive',
                adaptive_adversary=adversary,
            )
            obs = env.reset()
            done = False
            while not done:
                action = agent.select_action(obs, greedy=True)
                next_obs, reward, done, info = env.step(action)
                obs = next_obs
            goal_rates.append(int(info.get('goal_reached', False)))
            surr_accs.append(adversary.prediction_accuracy if hasattr(adversary, 'prediction_accuracy') else 0.0)

        # Last 50 episodes (converged adversary)
        gr_last50 = sum(goal_rates[-50:]) / 50
        sa_last50 = sum(surr_accs[-50:]) / 50
        # Full 200 episodes
        gr_full = sum(goal_rates) / len(goal_rates)
        sa_full = sum(surr_accs) / len(surr_accs)

        row = {
            'mode': mode, 'model': model_label, 'lam': lam_tag,
            'seed': seed,
            'goal_rate_last50': round(gr_last50, 4),
            'surr_acc_last50': round(sa_last50, 4),
            'goal_rate_full': round(gr_full, 4),
            'surr_acc_full': round(sa_full, 4),
        }
        results.append(row)
        print(f"  {mode}/{lam_tag}/seed_{seed} ({model_label}): "
              f"gr_last50={gr_last50:.3f} sa_last50={sa_last50:.3f} "
              f"gr_full={gr_full:.3f} sa_full={sa_full:.3f}")

# Save raw results
with open(out_csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
print(f"\nSaved {len(results)} rows to {out_csv}")

# Print summary (matching JAAMAS table format — best_model only)
print("\n=== Zero-Shot Robustness Summary (best_model, last-50-ep, mean +/- std across seeds) ===")
print(f"{'Mode':>25s} {'Lambda':>10s}  {'Goal Rate':>16s}  {'Surr Acc':>14s}")
print('-' * 72)
by_key = defaultdict(lambda: {'gr': [], 'sa': []})
for r in results:
    if r['model'] == 'best':
        by_key[(r['mode'], r['lam'])]['gr'].append(r['goal_rate_last50'])
        by_key[(r['mode'], r['lam'])]['sa'].append(r['surr_acc_last50'])
for (mode, lam), d in sorted(by_key.items()):
    gr_m, gr_s = np.mean(d['gr']), np.std(d['gr'])
    sa_m, sa_s = np.mean(d['sa']), np.std(d['sa'])
    print(f'{mode:>25s} {lam:>10s}  {gr_m:.3f} +/- {gr_s:.3f}  {sa_m:.3f} +/- {sa_s:.3f}')
