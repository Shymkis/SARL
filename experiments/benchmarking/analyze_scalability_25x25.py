"""Quick analysis of AGW 25x25 scalability results."""
import glob
import os
import pandas as pd

ROOT = 'experiments/benchmarking/results/scalability_25x25'


def parse_lam(tag):
    sign = -1 if tag[3] == 'm' else 1
    return sign * float(tag[4:].replace('_', '.'))


rows = []
for csv in sorted(glob.glob(os.path.join(ROOT, '**', 'train_log.csv'), recursive=True)):
    norm = csv.replace(os.sep, '/')
    parts = norm.split('/')
    lam_tag = next(p for p in parts if p.startswith('lam'))
    seed = int(next(p for p in parts if p.startswith('seed_')).split('_')[1])
    lam = parse_lam(lam_tag)
    df = pd.read_csv(csv)
    goal_col = 'goal_reached' if 'goal_reached' in df.columns else df.columns[-1]
    final100 = df.tail(100)[goal_col].mean()
    rows.append((lam, seed, len(df), round(100 * final100, 1)))

res = pd.DataFrame(rows, columns=['lam', 'seed', 'eps', 'final100_pct']).sort_values(['lam', 'seed'])
print("Per-cell final-100-ep goal rate:")
print(res.to_string(index=False))
print()
print("Mean by lambda (final 100 eps, 3 seeds):")
summary = res.groupby('lam')['final100_pct'].agg(['mean', 'std', 'count']).round(1)
print(summary.to_string())
