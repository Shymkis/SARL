"""
SARL Training Loop

Generic episodic training loop for Surrogate-Augmented Reinforcement Learning.
Computes the SARL reward internally:

    R = (1 - |λ|) · P + λ · (2A − 1)

where:
    P   = task performance signal ∈ {-1, +1} (derived from episode outcome)
    A   = surrogate accuracy over a rolling window of recent observations
    λ   = modelability alignment parameter ∈ [−1, 1]

This is a clean linear interpolation — no task-reward floor. At |λ|=1 the
task term vanishes by design; intermediate λ is recommended when task
performance matters. See CLAUDE.md §3 for the canonical reward definition.

Usage:
    trainer = SARLTrainer(config)
    log = trainer.train(env, agent, surrogate)

The env must have a gymnasium-like interface:
    obs = env.reset()
    obs, task_reward, done, info = env.step(action)

The surrogate must implement:
    surrogate.fit(examples)        — train on list of {'feature': val, ..., 'class': int}
    surrogate.accuracy(examples)   — fraction correctly predicted
    surrogate.obs_array_to_dict(obs) — convert obs array to feature dict
    surrogate.make_example(obs, action) — create a labeled example

The agent must implement:
    agent.select_action(obs) → int
    agent.store((obs, action, reward, next_obs, done))
    agent.update()
"""

from __future__ import annotations
import csv
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# SARL reward computation
# ---------------------------------------------------------------------------

def sarl_reward(
    task_perf: float,
    surr_acc: float,
    lam: float,
) -> float:
    """
    Compute the SARL episodic reward.

    R = (1 - |lambda|) * P + lambda * (2A - 1)

    This is a clean linear interpolation between task performance and
    modelability. At lambda=0, pure task reward. At |lambda|=1, pure
    modelability signal (task reward vanishes by design — use intermediate
    lambda values if task performance is desired).

    Args:
        task_perf: Task performance P in {-1, +1}.
        surr_acc:  Surrogate accuracy A in [0, 1].
        lam:       Alignment parameter lambda in [-1, 1].

    Returns:
        Scalar SARL reward.
    """
    task_weight = 1.0 - abs(lam)
    fidelity_signal = 2.0 * surr_acc - 1.0
    return task_weight * task_perf + lam * fidelity_signal


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SARLConfig:
    lam: float = 0.0                    # λ value
    n_episodes: int = 1000              # training episodes
    surrogate_update_freq: int = 10     # refit surrogate every N episodes
    surrogate_window: int = 500         # rolling obs window for surrogate fitting
    # alpha removed: no task floor, clean linear interpolation
    seed: int = 42
    log_freq: int = 50                  # print progress every N episodes
    log_path: Optional[str] = None      # CSV log path (None = no file logging)
    goal_window: int = 100              # rolling window for goal_rate reporting


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class SARLTrainer:
    """
    Episodic SARL training loop.

    The trainer:
    1. Runs episodes in the env with the agent.
    2. Collects (obs, action) pairs for the surrogate.
    3. Refits the surrogate every `surrogate_update_freq` episodes on the
       last `surrogate_window` examples.
    4. Computes the SARL reward at the end of each episode.
    5. Stores (obs, action, sarl_reward, next_obs, done) in the agent's replay
       buffer and triggers agent.update() at each step.
    6. Logs per-episode metrics to a CSV file if `log_path` is set.

    Note: For environments that already compute the SARL reward internally
    (e.g. AdversarialGridWorld), use the env's step() reward directly and
    set `use_env_reward=True` in train().
    """

    def __init__(self, config: SARLConfig):
        self.cfg = config

    def train(
        self,
        env,
        agent,
        surrogate,
        use_env_reward: bool = False,
        perf_fn=None,
    ) -> list:
        """
        Run the SARL training loop.

        Args:
            env: Gymnasium-style environment.
            agent: DQNAgent (or compatible).
            surrogate: DiscreteSurrogateObserver with obs_array_to_dict() + make_example().
            use_env_reward: If True, use the task reward from env.step() directly
                            (for envs that handle SARL reward internally).
            perf_fn: Optional callable (task_reward, info) → float ∈ {-1, +1}.
                     If None, uses sign(task_reward) clipped to {-1, +1}.

        Returns:
            List of per-episode log dicts.
        """
        cfg = self.cfg
        obs_buffer: deque = deque(maxlen=cfg.surrogate_window)
        goal_window: deque = deque(maxlen=cfg.goal_window)
        episode_log = []

        # Open CSV log
        csv_file = csv_writer = None
        if cfg.log_path:
            os.makedirs(os.path.dirname(cfg.log_path), exist_ok=True)
            csv_file = open(cfg.log_path, 'w', newline='')
            csv_writer = csv.DictWriter(csv_file, fieldnames=[
                "episode", "lambda", "seed", "goal_reached",
                "sarl_reward", "surr_accuracy", "steps",
            ])
            csv_writer.writeheader()

        try:
            for ep in range(cfg.n_episodes):
                obs = env.reset()
                done = False
                ep_steps = 0
                ep_task_rewards = []
                ep_examples = []

                while not done:
                    action = agent.select_action(obs)
                    result = env.step(action)
                    # Handle both 4-tuple (old gym) and 5-tuple (new gymnasium)
                    if len(result) == 4:
                        next_obs, task_reward, done, info = result
                    else:
                        next_obs, task_reward, terminated, truncated, info = result
                        done = terminated or truncated

                    # Collect example for surrogate
                    example = surrogate.make_example(obs, action)
                    ep_examples.append(example)
                    obs_buffer.append(example)

                    # Compute SARL reward
                    if use_env_reward:
                        reward = task_reward
                    else:
                        # Compute surrogate accuracy over rolling buffer
                        surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
                        # Derive task performance signal
                        if perf_fn is not None:
                            P = perf_fn(task_reward, info)
                        else:
                            P = max(-1.0, min(1.0, float(task_reward)))
                        reward = sarl_reward(P, surr_acc, cfg.lam)

                    agent.store((obs, action, reward, next_obs, float(done)))
                    agent.update()
                    obs = next_obs
                    ep_task_rewards.append(task_reward)
                    ep_steps += 1

                # End of episode: update surrogate
                if ep % cfg.surrogate_update_freq == 0 and cfg.lam != 0.0:
                    if len(obs_buffer) >= 5:
                        surrogate.fit(list(obs_buffer))

                # Episode metrics
                goal_reached = bool(info.get("goal_reached", False) if isinstance(info, dict) else False)
                goal_window.append(int(goal_reached))
                surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
                ep_sarl_reward = sum(ep_task_rewards)  # approximate; accurate for episodic reward

                row = {
                    "episode": ep,
                    "lambda": cfg.lam,
                    "seed": cfg.seed,
                    "goal_reached": int(goal_reached),
                    "sarl_reward": round(ep_sarl_reward, 4),
                    "surr_accuracy": round(surr_acc_ep, 4),
                    "steps": ep_steps,
                }
                episode_log.append(row)
                if csv_writer:
                    csv_writer.writerow(row)

                if (ep + 1) % cfg.log_freq == 0:
                    goal_rate = 100.0 * sum(goal_window) / len(goal_window)
                    print(
                        f"  ep {ep+1:4d}/{cfg.n_episodes}  "
                        f"goal={goal_rate:.1f}%  "
                        f"surr_acc={surr_acc_ep:.3f}  "
                        f"eps={agent.epsilon:.3f}"
                    )
        finally:
            if csv_file:
                csv_file.close()

        return episode_log
