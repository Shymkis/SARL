"""
Matched SARL vs MORL adaptive eval.

Evaluates SARL (dt_d4, trained p_obs=0.15) and MORL (trained p_obs=0.15)
models against adaptive adversary at BOTH p_obs=0.15 and p_obs=0.50.
All models trained in identical conditions for fair comparison.
"""
import sys, os, glob, csv
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(1, os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld'))

from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from models.dqn_agent import DQNAgent
from collections import defaultdict

EVAL_EPISODES = 200


def eval_model(model_path, obs_prob):
    agent = DQNAgent(obs_dim=13, action_dim=4)
    agent.load(model_path)
    agent.epsilon = 0.0

    adversary = AdaptiveAdversary()
    goal_rates, surr_accs = [], []

    for ep in range(EVAL_EPISODES):
        env = AdversarialGridWorld(
            grid_size=10, max_steps_per_episode=100,
            obstacle_probability=obs_prob,
            agent=agent, surr_weight=0.0,
            rendering=False, adversary_mode='adaptive',
            adaptive_adversary=adversary,
        )
        obs = env.reset()
        done = False
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)
            obs = next_obs
        goal_rates.append(int(info.get('goal_reached', False)))
        surr_accs.append(adversary.prediction_accuracy if hasattr(adversary, 'prediction_accuracy') else 0.0)

    gr = sum(goal_rates[-50:]) / 50
    sa = sum(surr_accs[-50:]) / 50
    return gr, sa


# Collect all models
models = []

# SARL models (dt_d4, p_obs=0.15 training)
for base in ['experiments/benchmarking/results/multiseed_20260331_001135',
             'experiments/benchmarking/results/multiseed_20260331_004828']:
    base_path = os.path.join(_REPO_ROOT, base)
    for mp in sorted(glob.glob(os.path.join(base_path, '*/surr_dt_d4/seed_*/model.pth'))):
        parts = os.path.normpath(mp).split(os.sep)
        lam = [p for p in parts if p.startswith('lam')][0]
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])
        models.append(('SARL', lam, seed, mp))

# MORL models (positive weights)
morl_pos = os.path.join(_REPO_ROOT, 'experiments/sarl_unified/results/morl_20260404_133301')
for mp in sorted(glob.glob(os.path.join(morl_pos, '*/seed_*/model.pth'))):
    parts = os.path.normpath(mp).split(os.sep)
    w = [p for p in parts if p.startswith('w')][0]
    seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])
    models.append(('MORL', w, seed, mp))

# MORL models (negative weights)
morl_neg = os.path.join(_REPO_ROOT, 'experiments/sarl_unified/results/morl_negative_fixed')
for mp in sorted(glob.glob(os.path.join(morl_neg, '*/seed_*/model.pth'))):
    parts = os.path.normpath(mp).split(os.sep)
    w = [p for p in parts if p.startswith('w')][0]
    seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])
    models.append(('MORL', w, seed, mp))

print(f'Total models to evaluate: {len(models)}')
print(f'Eval at p_obs=0.15 AND p_obs=0.50 ({len(models)*2} total evals)')
print()

results = []
for i, (method, tag, seed, mp) in enumerate(models):
    for obs_prob in [0.15, 0.50]:
        print(f'  [{i*2 + (1 if obs_prob==0.50 else 0) + 1}/{len(models)*2}] {method}/{tag}/seed_{seed} @ p={obs_prob}')
        gr, sa = eval_model(mp, obs_prob)
        results.append({
            'method': method, 'tag': tag, 'seed': seed,
            'obs_prob': obs_prob, 'gr': gr, 'sa': sa
        })
        print(f'    gr={gr:.3f} sa={sa:.3f}')

# Summary
for obs_prob in [0.15, 0.50]:
    print(f'\n=== Adaptive Eval at p_obs={obs_prob} ===')
    print(f'{"Method":>6s} {"Tag":>10s}  {"Goal Rate":>12s}  {"Surr Acc":>10s}')
    print('-' * 45)
    by_key = defaultdict(lambda: {'gr': [], 'sa': []})
    for r in results:
        if r['obs_prob'] == obs_prob:
            by_key[(r['method'], r['tag'])]['gr'].append(r['gr'])
            by_key[(r['method'], r['tag'])]['sa'].append(r['sa'])
    for (method, tag), d in sorted(by_key.items()):
        print(f'{method:>6s} {tag:>10s}  {np.mean(d["gr"]):.3f}+/-{np.std(d["gr"]):.3f}  '
              f'{np.mean(d["sa"]):.3f}+/-{np.std(d["sa"]):.3f}')
