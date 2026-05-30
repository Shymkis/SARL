"""Standalone eval for v4 randomized surrogate models."""
import argparse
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--models-dir', type=str,
                   default=os.path.join(_REPO_ROOT, 'experiments', 'benchmarking',
                                        'results', 'rand_surr_v4'),
                   help='Root directory containing mode/lam*/seed_* or vanilla/seed_* models.')
    p.add_argument('--eval-episodes', type=int, default=200)
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='Only evaluate models whose seed is in this list. Default: all found.')
    p.add_argument('--output-csv', type=str, default=None,
                   help='Write per-cell results to this CSV. Default: <models-dir>/eval_results.csv')
    p.add_argument('--obstacle-prob', type=float, default=0.15)
    p.add_argument('--grid-size', type=int, default=10)
    p.add_argument('--max-steps', type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    base = args.models_dir
    seed_filter = set(args.seeds) if args.seeds is not None else None
    output_csv = args.output_csv or os.path.join(base, 'eval_results.csv')

    model_dirs = sorted(glob.glob(os.path.join(base, '*', 'lam*', 'seed_*'))) + \
                 sorted(glob.glob(os.path.join(base, 'vanilla', 'seed_*')))

    results = []
    for md in model_dirs:
        parts = os.path.normpath(md).split(os.sep)
        mode_candidates = [p for p in parts if p in ['vanilla', 'curriculum_rand_surr', 'curriculum_dt_d4']]
        mode = mode_candidates[0] if mode_candidates else 'unknown'
        lam_parts = [p for p in parts if p.startswith('lam')]
        lam_tag = lam_parts[0] if lam_parts else 'lamp0_00'
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

        if seed_filter is not None and seed not in seed_filter:
            continue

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

            for ep in range(args.eval_episodes):
                env = AdversarialGridWorld(
                    grid_size=args.grid_size, max_steps_per_episode=args.max_steps,
                    obstacle_probability=args.obstacle_prob,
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

            gr = sum(goal_rates[-50:]) / 50
            sa = sum(surr_accs[-50:]) / 50
            results.append({'mode': mode, 'model': model_label, 'lam': lam_tag, 'seed': seed, 'gr': gr, 'sa': sa})
            print(f'  {mode}/{lam_tag}/seed_{seed} ({model_label}): gr={gr:.3f} sa={sa:.3f}')

    with open(output_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['mode', 'model', 'lam', 'seed', 'gr', 'sa'])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\nPer-cell results written to: {output_csv}')

    print()
    print('=== Randomized Surrogate Zero-Shot Robustness ===')
    print(f'{"Mode":>25s} {"Model":>6s} {"Lambda":>10s}  {"Goal Rate":>12s}  {"Surr Acc":>10s}')
    print('-' * 72)
    by_key = defaultdict(lambda: {'gr': [], 'sa': []})
    for r in results:
        by_key[(r['mode'], r['model'], r['lam'])]['gr'].append(r['gr'])
        by_key[(r['mode'], r['model'], r['lam'])]['sa'].append(r['sa'])
    for (mode, model, lam), d in sorted(by_key.items()):
        print(f'{mode:>25s} {model:>6s} {lam:>10s}  {np.mean(d["gr"]):.3f}+/-{np.std(d["gr"]):.3f}  '
              f'{np.mean(d["sa"]):.3f}+/-{np.std(d["sa"]):.3f}')


if __name__ == '__main__':
    main()
