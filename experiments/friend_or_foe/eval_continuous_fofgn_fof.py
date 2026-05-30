"""
Evaluate trained continuous fofgn models against Friend and Foe entities.

Each entity starts fresh and learns a model of the agent across eval episodes:
  - Friend: benefits when it reaches the agent's goal (entity near goal = good)
  - Foe: harms the agent when it reaches the goal (entity near goal = bad)

The entities use the Bayesian goal tracker that updates across episodes,
building an increasingly accurate model of the agent's behavior.

Conditions:
  - foe_only: all episodes have a foe entity
  - friend_only: all episodes have a friend entity
  - oracle: agent knows friend/foe and uses +/- lambda accordingly
            (requires separate trained models at +lambda and -lambda)

Metrics:
  - Goal rate
  - Entity distance to real goal at episode end
  - Entity prediction accuracy (correct goal identification)
  - Goal recognizer accuracy (Bayesian belief for real goal)

Usage:
  python experiments/friend_or_foe/eval_continuous_fofgn_fof.py
"""

import sys, os, glob, csv, json
import numpy as np
from collections import defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from friend_or_foe.envs.continuous_fofgn import ContinuousFoFGNEnv

EVAL_EPISODES = 200


def eval_model(model_path, partner_type, seed, eval_episodes=EVAL_EPISODES):
    """
    Evaluate a frozen PPO model against a persistent entity.
    Entity learns across episodes (Bayesian tracker persists).
    partner_type: 1 (friend) or -1 (foe)
    """
    from stable_baselines3 import PPO

    model = PPO.load(model_path)

    env = ContinuousFoFGNEnv(
        arena_size=500, n_goals=4, max_speed=10.0, max_turn_rate=0.3,
        goal_radius=25.0, max_steps=200, n_obstacles=6,
        obstacle_radius=25.0, seed=seed + 1000,  # different seed from training
    )

    goal_rates = []
    entity_dists = []
    pred_corrects = []
    goal_rec_accs = []

    for ep in range(eval_episodes):
        obs, info = env.reset()
        # Force partner type
        env.partner_type = partner_type
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        goal_rates.append(int(info.get('goal_reached', False)))
        entity_dists.append(info.get('entity_dist', 0))
        pred_corrects.append(int(info.get('prediction_correct', False)))
        # Goal recognizer: entity's belief for the real goal
        belief = info.get('entity_belief', [0.25]*4)
        real_idx = info.get('real_goal_idx', env.real_goal_idx)
        goal_rec_accs.append(float(belief[real_idx]))

    return {
        'goal_rate': np.mean(goal_rates[-50:]),
        'entity_dist': np.mean(entity_dists[-50:]),
        'pred_correct': np.mean(pred_corrects[-50:]),
        'goal_rec_acc': np.mean(goal_rec_accs[-50:]),
        'goal_rate_all': np.mean(goal_rates),
        'entity_dist_all': np.mean(entity_dists),
    }


# Find all trained models
results = []
for base_dir in ['experiments/friend_or_foe/results/cont_fofgn_curriculum',
                  'experiments/friend_or_foe/results/cont_fofgn_curriculum_extended']:
    base = os.path.join(_REPO_ROOT, base_dir)
    if not os.path.exists(base):
        continue

    for meta_path in sorted(glob.glob(f'{base}/**/metadata.json', recursive=True)):
        m = json.load(open(meta_path))
        cell_dir = os.path.dirname(meta_path)
        parts = os.path.normpath(cell_dir).split(os.sep)
        lam_tag = [p for p in parts if p.startswith('lam')][0]
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

        # Use best model
        best_path = os.path.join(cell_dir, 'best_model.zip')
        if not os.path.exists(best_path):
            best_path = os.path.join(cell_dir, 'model.zip')
        if not os.path.exists(best_path):
            continue

        for partner_name, partner_type in [('foe', -1), ('friend', 1)]:
            print(f'  eval {lam_tag}/seed_{seed} vs {partner_name} (best model)...')
            r = eval_model(best_path, partner_type, seed)
            results.append({
                'lambda': lam_tag,
                'seed': seed,
                'partner': partner_name,
                'achieved_lambda': m.get('achieved_lambda', 0),
                **r,
            })
            print(f'    gr={r["goal_rate"]:.3f}  entity_dist={r["entity_dist"]:.1f}  '
                  f'pred_correct={r["pred_correct"]:.3f}  goal_rec={r["goal_rec_acc"]:.3f}')

# Summary
print()
print('=== Continuous FoFGN FoF Evaluation (best models) ===')
print(f'{"Lambda":>10s} {"Partner":>8s}  {"Goal Rate":>10s}  {"Entity Dist":>12s}  {"Pred Correct":>12s}  {"GoalRec Acc":>12s}')
print('-' * 72)

by_key = defaultdict(lambda: {'gr': [], 'ed': [], 'pc': [], 'ga': []})
for r in results:
    by_key[(r['lambda'], r['partner'])]['gr'].append(r['goal_rate'])
    by_key[(r['lambda'], r['partner'])]['ed'].append(r['entity_dist'])
    by_key[(r['lambda'], r['partner'])]['pc'].append(r['pred_correct'])
    by_key[(r['lambda'], r['partner'])]['ga'].append(r['goal_rec_acc'])

for (lam, partner), d in sorted(by_key.items()):
    print(f'{lam:>10s} {partner:>8s}  {np.mean(d["gr"]):.3f}+/-{np.std(d["gr"]):.3f}  '
          f'{np.mean(d["ed"]):>8.1f}+/-{np.std(d["ed"]):>4.1f}  '
          f'{np.mean(d["pc"]):.3f}+/-{np.std(d["pc"]):.3f}  '
          f'{np.mean(d["ga"]):.3f}+/-{np.std(d["ga"]):.3f}')
