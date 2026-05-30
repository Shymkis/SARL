"""Eval SARL dt_d4 at lambda=+/-0.75 and +/-1.0 (from fill-in grid, p_obs=0.15 training)."""
import sys, os, glob
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(1, os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld'))

from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from models.dqn_agent import DQNAgent
from collections import defaultdict

EVAL_EPISODES = 200
base = os.path.join(_REPO_ROOT, 'experiments/benchmarking/results/multiseed_20260401_012445')

results = []
for lam_tag in ['lamm0_75', 'lamm1_00', 'lamp0_75', 'lamp1_00']:
    for seed in [0, 1, 2]:
        mp = os.path.join(base, lam_tag, 'surr_dt_d4', f'seed_{seed}', 'model.pth')
        if not os.path.exists(mp):
            print(f'  MISSING: {lam_tag}/seed_{seed}')
            continue

        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(mp)
        agent.epsilon = 0.0

        for obs_prob in [0.15, 0.50]:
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
            results.append({'lam': lam_tag, 'seed': seed, 'obs_prob': obs_prob, 'gr': gr, 'sa': sa})
            print(f'  {lam_tag}/seed_{seed} @ p={obs_prob}: gr={gr:.3f} sa={sa:.3f}')

for obs_prob in [0.15, 0.50]:
    print(f'\n=== SARL Extended at p_obs={obs_prob} ===')
    by_key = defaultdict(lambda: {'gr': [], 'sa': []})
    for r in results:
        if r['obs_prob'] == obs_prob:
            by_key[r['lam']]['gr'].append(r['gr'])
            by_key[r['lam']]['sa'].append(r['sa'])
    for lam, d in sorted(by_key.items()):
        print(f'  {lam}: {np.mean(d["gr"]):.3f}+/-{np.std(d["gr"]):.3f}  sa={np.mean(d["sa"]):.3f}')
