"""Adaptive-adversary eval for the AGW 25x25 scalability grid.

Reuses eval_one from eval_agw_adaptive.py so the adaptive-shark protocol
(DT-d4 external surrogate, rolling window, refit every 10 eps) is identical
to the 10x10 scalability comparison.
"""
import argparse
import csv
import glob
import os
import re
import sys
from datetime import datetime

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_THIS_DIR, '..', '..'))
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments', 'sad_rl'))

from eval_agw_adaptive import eval_one  # noqa: E402


def parse_lam(tag):
    m = re.match(r'lam([mp])(\d)_(\d+)', tag)
    if not m:
        return None
    sign = -1 if m.group(1) == 'm' else 1
    return sign * float(f"{m.group(2)}.{m.group(3)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models-dir', type=str,
                   default=os.path.join(_REPO_ROOT, 'experiments', 'benchmarking',
                                        'results', 'scalability_25x25'))
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--grid-size', type=int, default=25)
    p.add_argument('--max-steps', type=int, default=250)
    p.add_argument('--obstacle-prob', type=float, default=0.5)
    p.add_argument('--refit-freq', type=int, default=10)
    p.add_argument('--window', type=int, default=500)
    p.add_argument('--output-dir', type=str,
                   default=os.path.join(_REPO_ROOT, 'experiments', 'benchmarking',
                                        'results',
                                        'scalability_25x25_adaptive_eval_' +
                                        datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--model-files', type=str, nargs='+', default=['model.pth'],
                   help='Checkpoint filenames to eval per cell; e.g. model.pth best_model.pth')
    p.add_argument('--flat-layout', action='store_true',
                   help='Expect {models-dir}/lam*/seed_N/<model>. Default auto-detects '
                        'nested (surr_dt_d4/seed_N) vs flat (seed_N).')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Discover all lam dirs
    lam_dirs = sorted(d for d in os.listdir(args.models_dir)
                      if d.startswith('lam') and
                      os.path.isdir(os.path.join(args.models_dir, d)))

    def _candidate_paths(lam_dir, seed, model_file):
        """Try nested surr_dt_d4 layout then flat layout."""
        nested = os.path.join(args.models_dir, lam_dir, 'surr_dt_d4',
                              f'seed_{seed}', model_file)
        flat = os.path.join(args.models_dir, lam_dir, f'seed_{seed}', model_file)
        if args.flat_layout:
            return [flat]
        return [nested, flat]

    cells = []
    for lam_dir in lam_dirs:
        lam = parse_lam(lam_dir)
        for seed in args.seeds:
            for model_file in args.model_files:
                found = None
                for cand in _candidate_paths(lam_dir, seed, model_file):
                    if os.path.exists(cand):
                        found = cand
                        break
                if found is not None:
                    cells.append((lam_dir, lam, seed, model_file, found))

    print(f"AGW 25x25 adaptive-adversary eval")
    print(f"  cells:        {len(cells)}")
    print(f"  episodes/run: {args.episodes}")
    print(f"  grid_size:    {args.grid_size}")
    print(f"  max_steps:    {args.max_steps}")
    print(f"  obstacle_p:   {args.obstacle_prob}")
    print(f"  output:       {args.output_dir}")
    print()

    fieldnames = ['lam_dir', 'lam', 'seed', 'model_file', 'episode',
                  'goal_reached', 'surr_accuracy', 'steps']
    master_path = os.path.join(args.output_dir, 'all_results.csv')
    with open(master_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

    for i, (lam_dir, lam, seed, model_file, model_path) in enumerate(cells, 1):
        print(f"  [{i}/{len(cells)}] lam={lam:+.2f} seed={seed} "
              f"model={model_file} ...", flush=True)
        results = eval_one(
            model_path=model_path,
            n_episodes=args.episodes,
            grid_size=args.grid_size,
            max_steps=args.max_steps,
            obstacle_prob=args.obstacle_prob,
            external_refit_freq=args.refit_freq,
            external_window=args.window,
        )
        goal_mean = sum(r['goal_reached'] for r in results) / len(results)
        acc_mean = sum(r['surr_accuracy'] for r in results) / len(results)
        print(f"        goal_rate={100*goal_mean:.1f}%  surr_acc={acc_mean:.3f}")

        with open(master_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            for r in results:
                row = {'lam_dir': lam_dir, 'lam': lam, 'seed': seed,
                       'model_file': model_file, **r}
                w.writerow(row)

    print(f"\nDone. Results in: {args.output_dir}")


if __name__ == '__main__':
    main()
