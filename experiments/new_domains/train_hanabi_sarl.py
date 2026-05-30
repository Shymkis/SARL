"""
Hanabi-Lite SARL Training.

Trains a DQN agent in the cooperative Hanabi-Lite card game.
SAT-RL should improve coordination by making the agent predictable
to its partner. SAD-RL should hurt coordination by making the agent
unpredictable. This is the dedicated transparency environment.

Usage:
  python experiments/new_domains/train_hanabi_sarl.py --seeds 0 1 2
  python experiments/new_domains/train_hanabi_sarl.py --quick
"""

import argparse
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from new_domains.envs.hanabi_lite import HanabiLiteEnv, FEATURE_NAMES, OBS_DIM, ACTION_DIM
from common.agents.dqn import DQNAgent
from common.surrogates.discrete import DTDiscreteObserver
from common.training.sarl_trainer import sarl_reward
from common.utils.logging import lambda_to_str


def run_one(lam, seed, n_episodes, output_dir, surrogate_update_freq=10, surrogate_window=500):
    np.random.seed(seed)

    tag = lambda_to_str(lam)
    cell_dir = os.path.join(output_dir, f"lam{tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return

    env = HanabiLiteEnv(seed=seed)
    agent = DQNAgent(
        obs_dim=OBS_DIM, action_dim=ACTION_DIM,
        lr=1e-3, gamma=0.99, batch_size=32,
        memory_size=10_000, epsilon_start=1.0,
        epsilon_end=0.05, epsilon_decay=0.998, target_update=10,
    )
    surrogate = DTDiscreteObserver(max_depth=4, feature_names=FEATURE_NAMES)
    obs_buffer = deque(maxlen=surrogate_window)

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "seed", "score", "perfect",
        "sarl_reward", "surr_accuracy", "turns",
    ])
    writer.writeheader()

    score_window = deque(maxlen=100)

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)

            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
            P = max(-1.0, min(1.0, float(task_reward)))
            reward = sarl_reward(P, surr_acc, lam)

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            ep_reward += task_reward
            steps += 1

        if ep % surrogate_update_freq == 0 and len(obs_buffer) >= 5 and lam != 0:
            surrogate.fit(list(obs_buffer))

        score = info.get("score", 0)
        perfect = int(info.get("goal_reached", False))
        score_window.append(score)
        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        writer.writerow({
            "episode": ep, "lambda": lam, "seed": seed,
            "score": score, "perfect": perfect,
            "sarl_reward": round(ep_reward, 4),
            "surr_accuracy": round(surr_acc_ep, 4),
            "turns": steps,
        })

        if (ep + 1) % 100 == 0:
            avg_score = sum(score_window) / len(score_window)
            print(f"    ep {ep+1:4d}/{n_episodes}  lam={lam:+.2f}  "
                  f"avg_score={avg_score:.2f}/9  surr_acc={surr_acc_ep:.3f}  "
                  f"eps={agent.epsilon:.3f}")

    csv_file.close()
    agent.save(model_path)
    print(f"    Saved: {cell_dir}")


def main():
    parser = argparse.ArgumentParser(description="Hanabi-Lite SARL Training")
    parser.add_argument("--lambdas", type=float, nargs='+',
                        default=[-1.0, -0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75, 1.0])
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.lambdas = [-0.50, 0.0, 0.50]
        args.seeds = [0]
        args.episodes = 500

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"hanabi_{timestamp}"
    )

    total = len(args.lambdas) * len(args.seeds)
    print(f"=== Hanabi-Lite SARL Training ===")
    print(f"  Lambdas:  {args.lambdas}")
    print(f"  Seeds:    {args.seeds}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Output:   {output_dir}")
    print(f"  Total:    {total} runs")
    print()

    t0 = time.time()
    completed = 0
    for lam in args.lambdas:
        for seed in args.seeds:
            print(f"[{completed+1}/{total}] lam={lam:+.2f} seed={seed}")
            run_one(lam, seed, args.episodes, output_dir)
            completed += 1

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed:.1f}s ===")

    # Summary
    print("\n=== Summary (last 100 episodes) ===")
    for lam in args.lambdas:
        tag = lambda_to_str(lam)
        scores, accs = [], []
        for seed in args.seeds:
            lp = os.path.join(output_dir, f"lam{tag}", f"seed_{seed}", "train_log.csv")
            if os.path.exists(lp):
                rows = list(csv.DictReader(open(lp)))
                if rows:
                    last100 = rows[-100:]
                    scores.append(np.mean([int(r["score"]) for r in last100]))
                    accs.append(np.mean([float(r["surr_accuracy"]) for r in last100]))
        if scores:
            print(f"  lam={lam:+.2f}: score={np.mean(scores):.2f}+/-{np.std(scores):.2f}  "
                  f"surr_acc={np.mean(accs):.3f}")


if __name__ == "__main__":
    main()
