"""Evaluate MORL models against adaptive adversary at p_obs=0.50 (OOD stress test)."""
import sys, os, csv, glob
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(1, os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld'))

from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from models.dqn_agent import DQNAgent
from collections import defaultdict

EVAL_EPISODES = 200
OBS_PROB = 0.50

results = []
for morl_dir in ['experiments/sarl_unified/results/morl_20260404_133301',
                  'experiments/sarl_unified/results/morl_negative_fixed']:
    morl_path = os.path.join(_REPO_ROOT, morl_dir)
    if not os.path.exists(morl_path):
        continue
    for model_file in sorted(glob.glob(os.path.join(morl_path, '*', 'seed_*', 'model.pth'))):
        parts = os.path.normpath(model_file).split(os.sep)
        w_tag = [p for p in parts if p.startswith('w')][0]
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(model_file)
        agent.epsilon = 0.0

        adversary = AdaptiveAdversary()
        goal_rates, surr_accs = [], []

        for ep in range(EVAL_EPISODES):
            env = AdversarialGridWorld(
                grid_size=10, max_steps_per_episode=100,
                obstacle_probability=OBS_PROB,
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
        results.append({'w': w_tag, 'seed': seed, 'gr': gr, 'sa': sa})
        print(f'  {w_tag}/seed_{seed}: gr={gr:.3f} sa={sa:.3f}')

print()
print(f'=== MORL Under Adaptive Adversary (p_obs={OBS_PROB}) ===')
print(f'{"Weight":>10s}  {"Goal Rate":>12s}  {"Surr Acc":>10s}')
print('-' * 38)
by_key = defaultdict(lambda: {'gr': [], 'sa': []})
for r in results:
    by_key[r['w']]['gr'].append(r['gr'])
    by_key[r['w']]['sa'].append(r['sa'])
for w, d in sorted(by_key.items()):
    print(f'{w:>10s}  {np.mean(d["gr"]):.3f}+/-{np.std(d["gr"]):.3f}  '
          f'{np.mean(d["sa"]):.3f}+/-{np.std(d["sa"]):.3f}')
