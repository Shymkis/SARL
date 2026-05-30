"""Eval RARL protagonist models at p_obs=0.15 and 0.50."""
import sys, os
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(1, os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld'))

from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from models.dqn_agent import DQNAgent

EVAL_EPISODES = 200
base = os.path.join(_REPO_ROOT, 'experiments/sad_rl/results/rarl_20260401_012523/rarl')

for obs_prob in [0.15, 0.50]:
    grs, sas = [], []
    for seed in [0, 1, 2]:
        mp = os.path.join(base, f'seed_{seed}', 'protagonist.pth')
        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(mp)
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
        grs.append(gr)
        sas.append(sa)
        print(f'  RARL seed_{seed} @ p={obs_prob}: gr={gr:.3f} sa={sa:.3f}')

    print(f'RARL @ p_obs={obs_prob}: gr={np.mean(grs):.3f}+/-{np.std(grs):.3f}  sa={np.mean(sas):.3f}+/-{np.std(sas):.3f}')
    print()
