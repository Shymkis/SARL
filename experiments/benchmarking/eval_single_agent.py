"""Standalone eval script for single-agent zero-shot robustness."""
import sys, os, csv, glob
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
_GW_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')

sys.path.insert(0, _REPO_ROOT)
sys.path.insert(1, _GW_DIR)
sys.path.insert(2, os.path.join(_REPO_ROOT, 'experiments'))

from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from experiments.common.agents.dqn import DQNAgent
from collections import defaultdict

output_dir = os.path.join(_SCRIPT_DIR, 'results', 'single_agent_20260407_231636')
results = []

for mode in ['fixed', 'curriculum']:
    model_dirs = sorted(glob.glob(os.path.join(output_dir, mode, 'lam*', 'seed_*')))
    for md in model_dirs:
        parts = os.path.normpath(md).split(os.sep)
        lam_tag = [p for p in parts if p.startswith('lam')][0]
        seed_tag = [p for p in parts if p.startswith('seed_')][0]
        seed = int(seed_tag.split('_')[1])

        model_path = os.path.join(md, 'model.pth')
        if not os.path.exists(model_path):
            continue

        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(model_path)
        agent.epsilon = 0.0

        adversary = AdaptiveAdversary()
        goal_rates, surr_accs = [], []

        for ep in range(200):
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

        gr = sum(goal_rates[-50:]) / 50
        sa = sum(surr_accs[-50:]) / 50
        results.append({'mode': mode, 'lam': lam_tag, 'seed': seed, 'gr': gr, 'sa': sa})
        print(f'  {mode}/{lam_tag}/seed_{seed}: gr={gr:.3f} sa={sa:.3f}')

print()
print('=== Zero-Shot Adversarial Robustness ===')
print(f'{"Mode":>12s} {"Lambda":>10s}  {"Goal Rate":>12s}  {"Surr Acc":>10s}')
print('-' * 50)
by_key = defaultdict(lambda: {'gr': [], 'sa': []})
for r in results:
    by_key[(r['mode'], r['lam'])]['gr'].append(r['gr'])
    by_key[(r['mode'], r['lam'])]['sa'].append(r['sa'])
for (mode, lam), d in sorted(by_key.items()):
    print(f'{mode:>12s} {lam:>10s}  {np.mean(d["gr"]):.3f}+/-{np.std(d["gr"]):.3f}  '
          f'{np.mean(d["sa"]):.3f}+/-{np.std(d["sa"]):.3f}')
