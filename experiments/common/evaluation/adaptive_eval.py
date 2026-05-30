"""
Adaptive Adversary Evaluation Protocol.

Evaluates a frozen agent policy against a surrogate-based adversary that
refits its surrogate model every `refit_freq` episodes on a rolling window
of recent observations.

Protocol (from dissertation / SARL framework):
    1. Agent policy is frozen (epsilon=0, no gradient updates).
    2. Adversary uses a surrogate to predict the agent's next action.
    3. Every `refit_freq` episodes, the surrogate is refitted on the last
       `window` (obs, action) pairs.
    4. Goal rate and adversary accuracy are logged per episode.

Usage:
    config = AdaptiveEvalConfig(n_episodes=100, refit_freq=10, window=500)
    results = run_adaptive_eval(env, agent, surrogate, adversary, config)
"""

from __future__ import annotations
import csv
import os
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class AdaptiveEvalConfig:
    n_episodes: int = 100           # evaluation episodes per trial
    refit_freq: int = 10            # refit surrogate every N episodes
    window: int = 500               # rolling obs window size
    seed: int = 42
    log_path: Optional[str] = None


def run_adaptive_eval(
    env,
    agent,
    surrogate,
    config: AdaptiveEvalConfig,
    adversary=None,
) -> list:
    """
    Run the adaptive adversary evaluation protocol.

    Args:
        env: Gymnasium-style environment (may include built-in adversary).
        agent: Frozen DQNAgent (should call agent.freeze() before passing).
        surrogate: DiscreteSurrogateObserver — used to refit on new data.
        config: AdaptiveEvalConfig.
        adversary: Optional external adversary object with .predict(obs_dict) method.
                   If None, assumes the env handles adversary logic internally.

    Returns:
        List of per-episode result dicts with keys:
            episode, goal_reached, surr_accuracy, steps
    """
    obs_buffer: deque = deque(maxlen=config.window)
    results = []

    csv_file = csv_writer = None
    if config.log_path:
        os.makedirs(os.path.dirname(config.log_path), exist_ok=True)
        csv_file = open(config.log_path, 'w', newline='')
        csv_writer = csv.DictWriter(csv_file, fieldnames=[
            "episode", "goal_reached", "surr_accuracy", "steps",
        ])
        csv_writer.writeheader()

    try:
        for ep in range(config.n_episodes):
            obs = env.reset()
            done = False
            steps = 0

            while not done:
                action = agent.select_action(obs, greedy=True)
                # Record for surrogate
                example = surrogate.make_example(obs, action)
                obs_buffer.append(example)

                result = env.step(action)
                if len(result) == 4:
                    next_obs, _, done, info = result
                else:
                    next_obs, _, terminated, truncated, info = result
                    done = terminated or truncated

                obs = next_obs
                steps += 1

            # Refit surrogate periodically
            if ep % config.refit_freq == 0 and len(obs_buffer) >= 5:
                surrogate.fit(list(obs_buffer))

            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
            goal_reached = bool(info.get("goal_reached", False) if isinstance(info, dict) else False)

            row = {
                "episode": ep,
                "goal_reached": int(goal_reached),
                "surr_accuracy": round(surr_acc, 4),
                "steps": steps,
            }
            results.append(row)
            if csv_writer:
                csv_writer.writerow(row)

    finally:
        if csv_file:
            csv_file.close()

    return results
