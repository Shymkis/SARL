"""
RARL (Robust Adversarial Reinforcement Learning) Training Loop.

Implements the alternating minimax training protocol from:
    Pinto et al. 2017 "Robust Adversarial Reinforcement Learning"

In our AGW setting:
    Protagonist: DQNAgent navigating toward goal
    Adversary:   DQNAgent controlling obstacle placement

Protocol:
    1. Train protagonist for N_PROTO episodes (adversary frozen)
    2. Train adversary for N_ADV episodes (protagonist frozen)
    3. Repeat for total_cycles cycles.

The adversary observes the same state as the protagonist and outputs a
grid cell to place an obstacle. Its reward is the negative of the
protagonist's task reward (zero-sum).

Note: Requires the environment to support adversarial obstacle placement
via env.set_adversary_action(cell). For AdversarialGridWorld, this requires
adversary_mode="rarl" (to be implemented in Grid_World.py).

This module provides the training loop skeleton; environment integration
is completed in experiments/sad_rl/train_agw_rarl.py.
"""

from __future__ import annotations
import csv
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class RARLConfig:
    n_cycles: int = 10              # Number of alternating train cycles
    n_proto_episodes: int = 50      # Protagonist episodes per cycle
    n_adv_episodes: int = 50        # Adversary episodes per cycle
    seed: int = 42
    log_path: Optional[str] = None
    log_freq: int = 20


class RARLTrainer:
    """
    Alternating RARL training loop.

    Usage:
        trainer = RARLTrainer(config)
        log = trainer.train(env, protagonist, adversary)

    The env must support:
        obs = env.reset(mode='protagonist')  — resets for protagonist episode
        obs = env.reset(mode='adversary')    — resets for adversary episode
        obs, reward, done, info = env.step(action)

    protagonist / adversary: DQNAgent instances.
    """

    def __init__(self, config: RARLConfig):
        self.cfg = config

    def train(self, env, protagonist, adversary) -> list:
        cfg = self.cfg
        episode_log = []

        csv_file = csv_writer = None
        if cfg.log_path:
            os.makedirs(os.path.dirname(cfg.log_path), exist_ok=True)
            csv_file = open(cfg.log_path, 'w', newline='')
            csv_writer = csv.DictWriter(csv_file, fieldnames=[
                "cycle", "phase", "episode", "goal_reached", "reward", "steps",
            ])
            csv_writer.writeheader()

        try:
            for cycle in range(cfg.n_cycles):
                # -- Protagonist phase --
                adversary.freeze()
                for ep in range(cfg.n_proto_episodes):
                    row = self._run_episode(
                        env, protagonist, adversary,
                        phase="protagonist", cycle=cycle, ep=ep,
                        train_agent=protagonist,
                    )
                    episode_log.append(row)
                    if csv_writer:
                        csv_writer.writerow(row)

                # -- Adversary phase --
                protagonist.freeze()
                for ep in range(cfg.n_adv_episodes):
                    row = self._run_episode(
                        env, protagonist, adversary,
                        phase="adversary", cycle=cycle, ep=ep,
                        train_agent=adversary,
                    )
                    episode_log.append(row)
                    if csv_writer:
                        csv_writer.writerow(row)

                # Unfreeze both for next cycle
                protagonist.epsilon = protagonist.epsilon_end
                adversary.epsilon = adversary.epsilon_end

                if (cycle + 1) % max(1, cfg.n_cycles // 5) == 0:
                    print(f"  RARL cycle {cycle+1}/{cfg.n_cycles} complete")
        finally:
            if csv_file:
                csv_file.close()

        return episode_log

    def _run_episode(self, env, protagonist, adversary, phase, cycle, ep, train_agent):
        obs = env.reset()
        done = False
        steps = 0
        total_reward = 0.0

        while not done:
            proto_action = protagonist.select_action(obs)
            adv_action = adversary.select_action(obs)

            # Environment handles both actions; returns protagonist perspective.
            # RARLGridWorldWrapper returns 5-tuple: (obs, proto_reward, adv_reward, done, info)
            result = env.step_rarl(proto_action, adv_action)
            if len(result) == 5:
                next_obs, proto_reward, adv_reward, done, info = result
            elif len(result) == 4:
                next_obs, proto_reward, done, info = result
                adv_reward = -proto_reward
            else:
                next_obs, proto_reward, terminated, truncated, info = result
                done = terminated or truncated
                adv_reward = -proto_reward

            if phase == "protagonist":
                protagonist.store((obs, proto_action, proto_reward, next_obs, float(done)))
                protagonist.update()
            else:
                adversary.store((obs, adv_action, adv_reward, next_obs, float(done)))
                adversary.update()

            obs = next_obs
            total_reward += proto_reward
            steps += 1

        return {
            "cycle": cycle,
            "phase": phase,
            "episode": ep,
            "goal_reached": int(info.get("goal_reached", False) if isinstance(info, dict) else False),
            "reward": round(total_reward, 4),
            "steps": steps,
        }
