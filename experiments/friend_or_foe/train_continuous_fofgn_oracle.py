"""
Continuous FoFGN FoF — Oracle Training.

Single-policy oracle that receives partner_type in its observation and
learns context-dependent behavior: SAD when facing foe, SAT when facing
friend. Lambda = partner_type * lambda_mag each episode.

Comparison conditions (all trained in same 11-dim obs env):
  - oracle: obs[10] = partner_type, lambda = partner_type * lambda_mag
  - vanilla: obs[10] = 0, lambda = 0
  - fixed_sad: obs[10] = 0, lambda = -lambda_mag
  - fixed_sat: obs[10] = 0, lambda = +lambda_mag

All use curriculum with randomized surrogates + goal recognizer.

Usage:
  python experiments/friend_or_foe/train_continuous_fofgn_oracle.py --seeds 0 1 2
  python experiments/friend_or_foe/train_continuous_fofgn_oracle.py --quick
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import gymnasium as gym
from gymnasium import spaces

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from friend_or_foe.envs.continuous_fofgn import ContinuousFoFGNEnv
from common.training.sarl_trainer import sarl_reward


OBS_DIM_ORACLE = 11  # 10 base + 1 partner_type


class GoalRecognizerSurrogate:
    def accuracy(self, env):
        if hasattr(env, '_tracker') and env._tracker is not None:
            return float(env._tracker.belief[env.real_goal_idx])
        return 0.25


class ActionTracker:
    def __init__(self, n_bins=8):
        self.n_bins = n_bins
        self._history = []

    def observe(self, action):
        a = float(np.clip(action, -1, 1))
        self._history.append(min(int((a + 1) / 2 * (self.n_bins - 1)), self.n_bins - 1))

    def accuracy(self):
        if len(self._history) < 5:
            return 0.5
        correct = sum(1 for i in range(1, len(self._history))
                      if self._history[i] == self._history[i-1])
        return correct / max(len(self._history) - 1, 1)

    def reset(self):
        self._history = []


class SurrogatePool:
    def __init__(self, rng):
        self._rng = rng
        self._action_tracker = ActionTracker()
        self._goal_rec = GoalRecognizerSurrogate()
        self.current_type = 'goal_recognizer'

    def randomize(self):
        r = self._rng.random()
        if r < 0.40:
            self.current_type = 'goal_recognizer'
        elif r < 0.55:
            self.current_type = f'dt_d{self._rng.choice([2,3,4,5,6,7,8])}'
        elif r < 0.70:
            self.current_type = f'rf_t{self._rng.choice([5,10,20])}'
        elif r < 0.85:
            self.current_type = f'lr_C{self._rng.choice([0.01,0.1,1.0,10.0])}'
        else:
            self.current_type = f'bc_h{self._rng.choice([16,32,64])}'
        self._action_tracker.reset()
        return self.current_type

    def observe_action(self, action):
        self._action_tracker.observe(action)

    def get_accuracy(self, env):
        if self.current_type == 'goal_recognizer':
            return self._goal_rec.accuracy(env)
        return self._action_tracker.accuracy()


class OracleFoFGNWrapper(gym.Wrapper):
    """
    Wraps continuous fofgn with 11-dim obs (adds partner_type feature).
    Handles oracle mode (partner_type visible) vs baseline (partner_type=0).
    """

    def __init__(self, env, surrogate_pool, mode='oracle'):
        super().__init__(env)
        self.surrogate_pool = surrogate_pool
        self.mode = mode  # 'oracle', 'vanilla', 'fixed_sad', 'fixed_sat'
        self.lam = 0.0
        self.lambda_mag = 0.0
        self._prev_dist = 0.0
        self._start_dist = 0.0
        self.observation_space = spaces.Box(low=-1, high=1, shape=(OBS_DIM_ORACLE,), dtype=np.float32)

    def set_lambda_mag(self, mag):
        self.lambda_mag = mag

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.surrogate_pool.randomize()
        partner_type = self.env.partner_type

        # Set lambda based on mode
        if self.mode == 'oracle':
            self.lam = partner_type * self.lambda_mag
        elif self.mode == 'fixed_sad':
            self.lam = -self.lambda_mag
        elif self.mode == 'fixed_sat':
            self.lam = self.lambda_mag
        else:
            self.lam = 0.0

        self._start_dist = np.linalg.norm(self.env.goal_pos - self.env.agent_pos)
        self._prev_dist = self._start_dist

        # Build 11-dim obs
        partner_feat = float(partner_type) if self.mode == 'oracle' else 0.0
        obs_extended = np.append(obs, partner_feat).astype(np.float32)
        return obs_extended, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated

        self.surrogate_pool.observe_action(action[0] if hasattr(action, '__len__') else action)

        if done:
            surr_acc = self.surrogate_pool.get_accuracy(self.env)
            P = reward
            reward = sarl_reward(P, surr_acc, self.lam)
            info['surr_accuracy'] = surr_acc
            info['surrogate_type'] = self.surrogate_pool.current_type
            info['lambda_used'] = self.lam
        else:
            curr_dist = np.linalg.norm(self.env.goal_pos - self.env.agent_pos)
            shaping_scale = max(0.0, 1.0 - abs(self.lam) / 0.5)
            reward = 0.05 * shaping_scale * (self._prev_dist - curr_dist) / max(self._start_dist, 1.0)
            self._prev_dist = curr_dist
            info['surr_accuracy'] = 0.0
            info['surrogate_type'] = self.surrogate_pool.current_type
            info['lambda_used'] = self.lam

        partner_feat = float(self.env.partner_type) if self.mode == 'oracle' else 0.0
        obs_extended = np.append(obs, partner_feat).astype(np.float32)
        return obs_extended, reward, terminated, truncated, info


def train_condition(mode, target_lambda_mag, seed, total_timesteps, output_dir,
                    gate_threshold=0.70, gate_window=50, lambda_step=0.05,
                    patience_episodes=500, checkpoint_freq=50000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from common.utils.logging import lambda_to_str

    rng = np.random.default_rng(seed)

    if mode == 'vanilla':
        cell_dir = os.path.join(output_dir, 'vanilla', f'seed_{seed}')
    elif mode == 'oracle':
        mag_tag = lambda_to_str(target_lambda_mag)
        cell_dir = os.path.join(output_dir, 'oracle', f'mag{mag_tag}', f'seed_{seed}')
    else:
        tag = lambda_to_str(-target_lambda_mag if mode == 'fixed_sad' else target_lambda_mag)
        cell_dir = os.path.join(output_dir, mode, f'lam{tag}', f'seed_{seed}')

    os.makedirs(cell_dir, exist_ok=True)
    final_path = os.path.join(cell_dir, 'model.zip')
    if os.path.exists(final_path):
        print(f'    [skip] {cell_dir}')
        return

    base_env = ContinuousFoFGNEnv(
        arena_size=500, n_goals=4, max_speed=10.0, max_turn_rate=0.3,
        goal_radius=25.0, max_steps=200, n_obstacles=6,
        obstacle_radius=25.0, seed=seed,
    )
    pool = SurrogatePool(rng)
    env = OracleFoFGNWrapper(base_env, pool, mode=mode)

    # Curriculum state
    current_mag = 0.0
    max_achieved_mag = 0.0
    eps_at_level = 0
    plateau_stopped = False

    # Track SAD and SAT graduation separately for oracle
    sad_graduated_to = 0.0
    sat_graduated_to = 0.0

    class OracleCallback(BaseCallback):
        def __init__(self, verbose=0):
            super().__init__(verbose)
            self.episode_count = 0
            self.goal_window = deque(maxlen=gate_window)
            self.best_score = 0.0
            self.best_episode = 0
            self.best_mag = 0.0
            self.best_gr = 0.0
            self.total_steps = 0

            # Per-partner tracking
            self.friend_dists = deque(maxlen=100)
            self.foe_dists = deque(maxlen=100)
            self.friend_pred = deque(maxlen=100)
            self.foe_pred = deque(maxlen=100)

            self.csv_file = open(os.path.join(cell_dir, 'train_log.csv'), 'w', newline='')
            self.writer = csv.DictWriter(self.csv_file, fieldnames=[
                'episode', 'timestep', 'lambda_mag', 'lambda_used', 'partner_type',
                'mode', 'seed', 'goal_reached', 'entity_dist', 'prediction_correct',
                'surr_accuracy', 'surrogate_type', 'goal_rate_window',
                'friend_dist_avg', 'foe_dist_avg',
            ])
            self.writer.writeheader()

        def _on_step(self):
            nonlocal current_mag, max_achieved_mag, eps_at_level, plateau_stopped
            nonlocal sad_graduated_to, sat_graduated_to
            self.total_steps += 1

            for i, done in enumerate(self.locals.get('dones', [])):
                if done:
                    info = self.locals['infos'][i]
                    self.episode_count += 1
                    eps_at_level += 1

                    goal_reached = info.get('goal_reached', False)
                    self.goal_window.append(int(goal_reached))
                    gr = sum(self.goal_window) / len(self.goal_window) if self.goal_window else 0

                    partner_type = info.get('partner_type', 1)
                    entity_dist = info.get('entity_dist', 0)
                    pred_correct = info.get('prediction_correct', False)

                    if partner_type == 1:
                        self.friend_dists.append(entity_dist)
                        self.friend_pred.append(int(pred_correct))
                    else:
                        self.foe_dists.append(entity_dist)
                        self.foe_pred.append(int(pred_correct))

                    # Graduation
                    if (len(self.goal_window) >= gate_window and
                            eps_at_level >= gate_window and
                            gr >= gate_threshold and
                            current_mag < target_lambda_mag):
                        prev_mag = current_mag
                        current_mag = min(current_mag + lambda_step, target_lambda_mag)
                        max_achieved_mag = current_mag
                        eps_at_level = 0
                        env.set_lambda_mag(current_mag)

                        if mode == 'oracle':
                            sad_graduated_to = current_mag
                            sat_graduated_to = current_mag

                        print(f'    [GRADUATE] ep {self.episode_count}: mag {prev_mag:.2f} -> {current_mag:.2f} (gr={gr:.2f})')

                    # Plateau
                    if (eps_at_level > patience_episodes and
                            current_mag < target_lambda_mag and
                            current_mag > 0 and not plateau_stopped):
                        plateau_stopped = True
                        print(f'    [PLATEAU] ep {self.episode_count}: stuck at mag={current_mag:.2f}')

                    # Best model
                    if len(self.goal_window) >= gate_window:
                        score = current_mag * 1000 + gr
                        best_s = self.best_mag * 1000 + self.best_gr
                        if score > best_s and gr >= 0.5:
                            self.best_gr = gr
                            self.best_episode = self.episode_count
                            self.best_mag = current_mag
                            self.model.save(os.path.join(cell_dir, 'best_model.zip'))

                    fd = sum(self.friend_dists) / len(self.friend_dists) if self.friend_dists else 0
                    foed = sum(self.foe_dists) / len(self.foe_dists) if self.foe_dists else 0

                    self.writer.writerow({
                        'episode': self.episode_count,
                        'timestep': self.total_steps,
                        'lambda_mag': round(current_mag, 4),
                        'lambda_used': round(info.get('lambda_used', 0), 4),
                        'partner_type': partner_type,
                        'mode': mode, 'seed': seed,
                        'goal_reached': int(goal_reached),
                        'entity_dist': round(entity_dist, 1),
                        'prediction_correct': int(pred_correct),
                        'surr_accuracy': round(info.get('surr_accuracy', 0), 4),
                        'surrogate_type': info.get('surrogate_type', ''),
                        'goal_rate_window': round(gr, 4),
                        'friend_dist_avg': round(fd, 1),
                        'foe_dist_avg': round(foed, 1),
                    })

                    if self.episode_count % 100 == 0:
                        print(f'    ep {self.episode_count}  mag={current_mag:.2f}  '
                              f'goal={gr:.2f}  friend_d={fd:.0f}  foe_d={foed:.0f}')

            # Checkpoint
            if self.total_steps % checkpoint_freq == 0 and self.total_steps > 0:
                ckpt = os.path.join(cell_dir, f'checkpoint_{self.total_steps}.zip')
                self.model.save(ckpt)

            return True

        def _on_training_end(self):
            self.csv_file.close()

    callback = OracleCallback()

    model = PPO(
        'MlpPolicy', env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        verbose=0, seed=seed, device='cpu',
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(final_path)

    meta = {
        'mode': mode,
        'target_lambda_mag': target_lambda_mag,
        'achieved_lambda_mag': round(max_achieved_mag, 4),
        'sad_graduated_to': round(sad_graduated_to, 4) if mode == 'oracle' else None,
        'sat_graduated_to': round(sat_graduated_to, 4) if mode == 'oracle' else None,
        'plateau': plateau_stopped,
        'seed': seed,
        'total_timesteps': total_timesteps,
        'total_episodes': callback.episode_count,
        'final_goal_rate': round(sum(list(callback.goal_window)[-100:]) / min(100, len(callback.goal_window)), 4),
        'obs_dim': OBS_DIM_ORACLE,
        'best_model': {
            'episode': callback.best_episode,
            'lambda_mag': round(callback.best_mag, 4),
            'goal_rate': round(callback.best_gr, 4),
        },
        'final_friend_dist': round(sum(callback.friend_dists) / max(len(callback.friend_dists), 1), 1),
        'final_foe_dist': round(sum(callback.foe_dists) / max(len(callback.foe_dists), 1), 1),
        'timestamp': datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f'    Done: {mode} achieved_mag={max_achieved_mag:.2f}  '
          f'best@ep{callback.best_episode}(mag={callback.best_mag:.2f},gr={callback.best_gr:.2f})')


def main():
    parser = argparse.ArgumentParser(description='Continuous FoFGN Oracle FoF')
    parser.add_argument('--lambda-mag', type=float, default=0.50,
                        help='Target lambda magnitude for oracle/fixed conditions')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--timesteps', type=int, default=500000)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if args.quick:
        args.seeds = [0]
        args.timesteps = 100000

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, 'results', f'cont_fofgn_oracle_{timestamp}'
    )

    print(f'=== Continuous FoFGN Oracle FoF ===')
    print(f'  Lambda mag: {args.lambda_mag}')
    print(f'  Seeds:      {args.seeds}')
    print(f'  Timesteps:  {args.timesteps}')
    print(f'  Obs dim:    {OBS_DIM_ORACLE} (10 base + 1 partner_type)')
    print(f'  Output:     {output_dir}')
    print()

    t0 = time.time()

    # Train all conditions in same 11-dim env
    for cond in ['vanilla', 'oracle', 'fixed_sad', 'fixed_sat']:
        for seed in args.seeds:
            print(f'--- {cond} / seed {seed} ---')
            train_condition(
                mode=cond,
                target_lambda_mag=args.lambda_mag,
                seed=seed,
                total_timesteps=args.timesteps,
                output_dir=output_dir,
            )
            print()

    elapsed = time.time() - t0
    print(f'=== Done in {elapsed:.1f}s ===')

    # Summary
    print('\n=== Summary ===')
    for meta_path in sorted(glob.glob(f'{output_dir}/**/metadata.json', recursive=True)):
        m = json.load(open(meta_path))
        parts = os.path.normpath(meta_path).split(os.sep)
        cond = m.get('mode', '?')
        seed = m.get('seed', '?')
        print(f'  {cond}/seed_{seed}: achieved_mag={m.get("achieved_lambda_mag",0):.2f}  '
              f'friend_d={m.get("final_friend_dist",0):.0f}  foe_d={m.get("final_foe_dist",0):.0f}  '
              f'gr={m.get("final_goal_rate",0):.3f}')


if __name__ == '__main__':
    import glob
    main()
