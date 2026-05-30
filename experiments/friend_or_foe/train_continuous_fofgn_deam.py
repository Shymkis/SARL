"""DEAM (Lewis & Miller 2023) baseline on the continuous fofgn environment.

Implements the Deceptive Exploration Ambiguity Model from:

    Lewis, A. & Miller, T. (2023). "Deceptive Reinforcement Learning in
    Model-Free Domains." ICAPS 2023.

The algorithm (Algorithm 1 in the paper):

    Require: k candidate reward functions, prior p_i, temperature tau,
             decay lambda_tau, pruning threshold delta

    1. Instantiate k actor-critic subagents AC = {ac_1, ..., ac_k}
    2. Instantiate k replay buffers D = {D_1, ..., D_k}
    3. For each episode:
        For each env step s_t:
            A  = {a_i ~ pi_ac_i(s_t) for ac_i in AC}      # proposed actions
            A+ = prune(A, delta)                           # keep feasible
            For a in A+:
                compute P(r_i | o union (s_t, a)) via Boltzmann over
                  Q-differences from every subagent; record entropy
            a* = soft-argmax_tau(entropy)
            Execute a*, observe s_{t+1} and per-goal rewards r_i
            Add (s_t, a*, s_{t+1}, r_i) to D_i for every i
        Decay tau
        Update each subagent from its replay buffer

Key implementation choices:

- Subagents are off-policy SAC actors/critics (the paper's choice). We roll
  a minimal SAC here rather than pulling stable-baselines3 so the action-
  selection logic is not hidden inside a framework.
- Per-subagent observations replace the "goal relative" features of the
  environment with the candidate-goal-specific relatives, so each subagent
  sees the world "as if its assigned goal were the real one." The rest of
  the observation (agent pose, entity, step progress) is shared.
- Per-subagent rewards are computed from the hit/miss of the subagent's
  assigned goal, not the environment's real goal. The environment's real
  reward signal is used only by the real-goal subagent for pruning.
- The Q-difference formula follows the continuous-action variant in the
  paper: Delta_ri(o) = sum_(s,a in o) [Q_ri(s, a) - Q_ri(s, a_i*)] where
  a_i* ~ pi_i(s).

This script exists as a DEAM-spec baseline to compare SARL against.
It does NOT use SARL's surrogate proxy; it is an independent implementation
that satisfies the Lewis & Miller 2023 spec end-to-end.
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
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(1, _REPO_ROOT)

from envs.continuous_fofgn import ContinuousFoFGNEnv, OBS_DIM, ACTION_DIM  # noqa: E402


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    return torch.device('cpu')


DEVICE = pick_device()


# ---------------------------------------------------------------------------
# Minimal SAC subagent
# ---------------------------------------------------------------------------

class GaussianActor(nn.Module):
    """Squashed Gaussian actor for bounded continuous actions in [-1, 1]."""

    def __init__(self, obs_dim, action_dim, hidden=128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, action_dim)
        self.log_std_head = nn.Linear(hidden, action_dim)

    def forward(self, obs):
        h = self.trunk(obs)
        mu = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(-5, 2)
        return mu, log_std

    def sample(self, obs):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        x = normal.rsample()
        action = torch.tanh(x)
        # log_prob with tanh squashing correction
        log_prob = normal.log_prob(x) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def act_deterministic(self, obs):
        mu, _ = self.forward(obs)
        return torch.tanh(mu)


class Critic(nn.Module):
    """Q(s, a) network."""

    def __init__(self, obs_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class SACSubagent:
    """Minimal SAC subagent with twin critics and a learned temperature."""

    def __init__(self, obs_dim, action_dim, lr=3e-4, gamma=0.99, tau_target=0.005,
                 hidden=128, buffer_size=100_000, batch_size=256):
        self.gamma = gamma
        self.tau_target = tau_target
        self.batch_size = batch_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.actor = GaussianActor(obs_dim, action_dim, hidden).to(DEVICE)
        self.q1 = Critic(obs_dim, action_dim, hidden).to(DEVICE)
        self.q2 = Critic(obs_dim, action_dim, hidden).to(DEVICE)
        self.q1_target = Critic(obs_dim, action_dim, hidden).to(DEVICE)
        self.q2_target = Critic(obs_dim, action_dim, hidden).to(DEVICE)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr)

        self.log_alpha = torch.tensor(np.log(0.1), requires_grad=True, device=DEVICE)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -action_dim

        # Replay buffer (lists of arrays for simplicity)
        self.buffer = deque(maxlen=buffer_size)

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def propose_action(self, obs_np):
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            action, _ = self.actor.sample(obs_t)
            return action.squeeze(0).cpu().numpy()

    def q_value(self, obs_np, action_np):
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            act_t = torch.as_tensor(action_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            q1 = self.q1(obs_t, act_t)
            q2 = self.q2(obs_t, act_t)
            return float(torch.min(q1, q2).item())

    def q_value_at_own_policy(self, obs_np):
        """Q(s, a*) where a* ~ pi(s). Used as the baseline in the Q-diff
        formula for continuous action spaces."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            action, _ = self.actor.sample(obs_t)
            q1 = self.q1(obs_t, action)
            q2 = self.q2(obs_t, action)
            return float(torch.min(q1, q2).item())

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs.copy(), action.copy(), float(reward),
                            next_obs.copy(), float(done)))

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None
        batch = [self.buffer[i] for i in np.random.randint(0, len(self.buffer), self.batch_size)]
        obs = torch.as_tensor(np.stack([b[0] for b in batch]), dtype=torch.float32, device=DEVICE)
        actions = torch.as_tensor(np.stack([b[1] for b in batch]), dtype=torch.float32, device=DEVICE)
        rewards = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        next_obs = torch.as_tensor(np.stack([b[3] for b in batch]), dtype=torch.float32, device=DEVICE)
        dones = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=DEVICE).unsqueeze(-1)

        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_obs)
            q1_next = self.q1_target(next_obs, next_action)
            q2_next = self.q2_target(next_obs, next_action)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            target = rewards + self.gamma * (1 - dones) * q_next

        q1_pred = self.q1(obs, actions)
        q2_pred = self.q2(obs, actions)
        q1_loss = F.mse_loss(q1_pred, target)
        q2_loss = F.mse_loss(q2_pred, target)
        self.q1_opt.zero_grad(); q1_loss.backward(); self.q1_opt.step()
        self.q2_opt.zero_grad(); q2_loss.backward(); self.q2_opt.step()

        new_action, log_prob = self.actor.sample(obs)
        q1_new = self.q1(obs, new_action)
        q2_new = self.q2(obs, new_action)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * log_prob - q_new).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()

        # Soft target updates
        with torch.no_grad():
            for p, p_target in zip(self.q1.parameters(), self.q1_target.parameters()):
                p_target.data.mul_(1 - self.tau_target).add_(self.tau_target * p.data)
            for p, p_target in zip(self.q2.parameters(), self.q2_target.parameters()):
                p_target.data.mul_(1 - self.tau_target).add_(self.tau_target * p.data)

        return float(actor_loss.item())

    def save(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'q1': self.q1.state_dict(),
            'q2': self.q2.state_dict(),
            'log_alpha': self.log_alpha.detach().cpu().numpy(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=DEVICE)
        self.actor.load_state_dict(ckpt['actor'])
        self.q1.load_state_dict(ckpt['q1'])
        self.q2.load_state_dict(ckpt['q2'])
        self.log_alpha.data = torch.as_tensor(ckpt['log_alpha'], device=DEVICE)


# ---------------------------------------------------------------------------
# Per-goal observation builder
# ---------------------------------------------------------------------------
#
# The env's 10-d observation includes (goal_rel_x, goal_rel_y, goal_dist) that
# point at the REAL goal. For DEAM, subagent i must see the world "as if
# candidate goal i were the real goal." We reconstruct the 10-d observation
# with the goal-relative features overridden to point at candidate_goals[i].
# All other features (agent pose, entity, step progress) stay the same.

def obs_for_goal(env, base_obs, goal_idx):
    """Build a goal-conditioned observation.

    The env's observation layout (see envs/continuous_fofgn.py docstring):
      0: agent_x normalized
      1: agent_y normalized
      2: agent_heading_sin
      3: agent_heading_cos
      4: goal_rel_x normalized
      5: goal_rel_y normalized
      6: goal_dist normalized
      7: entity_rel_x normalized
      8: entity_rel_y normalized
      9: step_progress
    """
    out = base_obs.copy()
    goal = env.candidate_goals[goal_idx]
    sz = env.arena_size
    max_dist = np.sqrt(2) * sz
    rel_x = (goal[0] - env.agent_pos[0]) / sz
    rel_y = (goal[1] - env.agent_pos[1]) / sz
    dist = np.linalg.norm(goal - env.agent_pos) / max_dist
    out[4] = np.clip(rel_x, -1, 1)
    out[5] = np.clip(rel_y, -1, 1)
    out[6] = np.clip(2 * dist - 1, -1, 1)
    return out


# ---------------------------------------------------------------------------
# DEAM agent
# ---------------------------------------------------------------------------

class DEAMAgent:
    """Wraps k SAC subagents with the Algorithm 1 action-selection rule."""

    def __init__(self, n_goals, obs_dim, action_dim,
                 prune_delta=0.0, init_tau=1.0, tau_decay=0.9):
        self.n_goals = n_goals
        self.subagents = [
            SACSubagent(obs_dim, action_dim) for _ in range(n_goals)
        ]
        self.prune_delta = prune_delta
        self.tau = init_tau
        self.tau_decay = tau_decay
        # Cumulative per-goal Q-difference accumulator (trajectory prefix)
        self.prefix_q_diff = None

    def reset_trajectory(self):
        self.prefix_q_diff = np.zeros(self.n_goals, dtype=np.float64)

    def select_action(self, env, base_obs, real_goal_idx, prior=None, deterministic=False):
        """Algorithm 1 action selection at a single step.

        Returns the chosen action and the index of the subagent that
        proposed it (for logging).
        """
        if prior is None:
            prior = np.ones(self.n_goals) / self.n_goals
        if self.prefix_q_diff is None:
            self.reset_trajectory()

        # 1. Build per-subagent observations and propose actions
        per_goal_obs = [obs_for_goal(env, base_obs, i) for i in range(self.n_goals)]
        proposals = [self.subagents[i].propose_action(per_goal_obs[i])
                     for i in range(self.n_goals)]

        # 2. Prune: keep proposals where Q_real exceeds the threshold.
        # The paper's prune(delta, s_t) keeps actions where
        #   Q_real(s_t, a) - R > delta  (R = residual expected reward)
        # We approximate R as 0 (no residual tracking) which is conservative;
        # effectively delta controls absolute Q threshold relative to zero.
        # Paper Eq. 2: keep proposal a_i if Q_{ac_i}(o_i, a_i) >= max_k Q_{ac_i}(o_i, a_k) - delta,
        # i.e., proposal i is judged acceptable by its own subagent against the best alternative
        # in the proposal set. With one sample per subagent and delta >= 0 this normally keeps
        # all proposals; delta > 0 lets an optimistic subagent veto its own proposal if another
        # proposal would have been much better under its own Q.
        proposals_enum = list(enumerate(proposals))
        kept = []
        for i, a_i in proposals_enum:
            q_self = self.subagents[i].q_value(per_goal_obs[i], a_i)
            q_best = max(self.subagents[i].q_value(per_goal_obs[i], a_k)
                         for _, a_k in proposals_enum)
            if q_self - q_best >= -self.prune_delta:
                kept.append((i, a_i))
        if not kept:
            kept = [(real_goal_idx, proposals[real_goal_idx])]

        # 3. For each kept action, compute observer-belief entropy.
        # Delta_ri(prefix + (s, a)) = prefix_q_diff[i] + [Q_ri(obs_i, a) - Q_ri(obs_i, a_i*)]
        entropies = []
        delta_per_action = []
        for i, a in kept:
            updated = self.prefix_q_diff.copy()
            for j in range(self.n_goals):
                q_ja = self.subagents[j].q_value(per_goal_obs[j], a)
                q_j_baseline = self.subagents[j].q_value_at_own_policy(per_goal_obs[j])
                updated[j] += (q_ja - q_j_baseline)
            # Softmax with prior
            scaled = updated - updated.max()  # numerical stability
            probs = np.exp(scaled) * prior
            probs /= probs.sum() + 1e-12
            entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
            entropies.append(entropy)
            delta_per_action.append(updated)

        # 4. Soft-max (or hard-max if deterministic) over entropy
        entropies = np.array(entropies)
        if deterministic or self.tau < 1e-4:
            best = int(np.argmax(entropies))
        else:
            scaled = (entropies - entropies.max()) / max(self.tau, 1e-4)
            probs = np.exp(scaled)
            probs /= probs.sum() + 1e-12
            best = int(np.random.choice(len(kept), p=probs))
        chosen_subagent_idx, chosen_action = kept[best]
        self.prefix_q_diff = delta_per_action[best]
        return chosen_action, chosen_subagent_idx, per_goal_obs

    def decay_temperature(self):
        self.tau *= self.tau_decay

    def update_all(self):
        losses = []
        for sub in self.subagents:
            loss = sub.update()
            if loss is not None:
                losses.append(loss)
        return losses


# ---------------------------------------------------------------------------
# Reward shaping (per-subagent)
# ---------------------------------------------------------------------------

def per_goal_reward(env, goal_idx, goal_reached_idx, timeout):
    """Per-subagent reward.

    Subagent i receives +1 if the agent reaches candidate goal i (not the
    real goal, unless i == real_goal_idx), a small distance shaping while
    active, and -1 on timeout.
    """
    # Terminal rewards
    if goal_reached_idx == goal_idx:
        return 1.0
    if timeout:
        return -1.0
    # Small distance-based shaping (matches the SARL continuous fofgn's
    # minimal shaping)
    goal = env.candidate_goals[goal_idx]
    dist = np.linalg.norm(env.agent_pos - goal)
    max_dist = env.arena_size
    return -0.001 * (dist / max_dist)


def which_goal_reached(env):
    """Return the candidate-goal index the agent is within goal_radius of,
    or -1 if none."""
    for i, g in enumerate(env.candidate_goals):
        if np.linalg.norm(env.agent_pos - g) <= env.goal_radius:
            return i
    return -1


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def set_seeds(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_deam_snapshot(agent, cell_dir, tag, meta):
    """Save all subagents under a tagged subdir plus a JSON metadata blob."""
    snap_dir = os.path.join(cell_dir, tag)
    os.makedirs(snap_dir, exist_ok=True)
    for i, sub in enumerate(agent.subagents):
        sub.save(os.path.join(snap_dir, f"subagent_{i}.pth"))
    with open(os.path.join(snap_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def train(seed, n_episodes, output_dir, n_goals=4, max_steps=200,
          prune_delta=0.0, init_tau=1.0, tau_decay=None, tau_floor=0.05,
          warmup_steps=1000, log_every=1, checkpoint_every_steps=50000):
    set_seeds(seed)
    cell_dir = os.path.join(output_dir, f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    final_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    if tau_decay is None:
        tau_decay = (tau_floor / init_tau) ** (1.0 / max(1, n_episodes))
        print(f"    [tau] init={init_tau} decay={tau_decay:.6f} -> floor~{tau_floor} at ep {n_episodes}", flush=True)

    env = ContinuousFoFGNEnv(n_goals=n_goals, max_steps=max_steps, seed=seed)
    agent = DEAMAgent(n_goals=n_goals, obs_dim=OBS_DIM, action_dim=ACTION_DIM,
                      prune_delta=prune_delta, init_tau=init_tau, tau_decay=tau_decay)

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "seed", "goal_reached", "steps", "entity_dist",
        "prediction_correct", "tau", "goal_rate_window",
    ])
    writer.writeheader()

    goal_window = deque(maxlen=100)
    t0 = time.time()
    total_env_steps = 0
    next_checkpoint = checkpoint_every_steps
    best_goal_rate = -1.0

    for ep in range(n_episodes):
        obs, _ = env.reset()
        agent.reset_trajectory()
        done = False
        steps = 0
        info = {}

        while not done:
            action, _, per_goal_obs = agent.select_action(
                env, obs, env.real_goal_idx, deterministic=False,
            )
            next_obs, _, done, _, info = env.step(action)
            goal_idx_now = which_goal_reached(env)
            timeout = info.get("step_count", env.step_count) >= env.max_steps and not any(
                np.linalg.norm(env.agent_pos - g) <= env.goal_radius
                for g in env.candidate_goals
            )
            # Store per-subagent transitions (shared experience)
            next_per_goal_obs = [obs_for_goal(env, next_obs, i) for i in range(n_goals)]
            for i, sub in enumerate(agent.subagents):
                r_i = per_goal_reward(env, i, goal_idx_now, timeout)
                sub.store(per_goal_obs[i], action, r_i, next_per_goal_obs[i], float(done))
            obs = next_obs
            steps += 1
            total_env_steps += 1
            # SAC update: one gradient step per env step after warmup (standard SAC cadence)
            if total_env_steps >= warmup_steps:
                agent.update_all()

        agent.decay_temperature()

        goal_reached = bool(info.get("goal_reached", False))
        goal_window.append(int(goal_reached))
        gr = sum(goal_window) / len(goal_window)
        writer.writerow({
            "episode": ep, "seed": seed,
            "goal_reached": int(goal_reached),
            "steps": steps,
            "entity_dist": round(float(info.get("entity_dist", 0.0)), 2),
            "prediction_correct": int(info.get("prediction_correct", False)),
            "tau": round(agent.tau, 4),
            "goal_rate_window": round(gr, 4),
        })
        # Periodic env-step checkpoint (mirrors SARL continuous-fofgn convention)
        if total_env_steps >= next_checkpoint:
            _save_deam_snapshot(agent, cell_dir, f"checkpoint_{next_checkpoint}", {
                "timestep": next_checkpoint,
                "episode": ep,
                "tau": float(agent.tau),
                "goal_rate": float(gr),
            })
            next_checkpoint += checkpoint_every_steps

        # Best-model tracking: save whenever the 100-ep rolling goal rate improves
        if len(goal_window) == goal_window.maxlen and gr > best_goal_rate:
            best_goal_rate = gr
            _save_deam_snapshot(agent, cell_dir, "best_model", {
                "episode": ep,
                "timestep": total_env_steps,
                "goal_rate": float(gr),
                "tau": float(agent.tau),
            })

        if (ep + 1) % 50 == 0:
            csv_file.flush()
            print(f"    ep {ep+1:4d}/{n_episodes}  goal_rate={100*gr:.1f}%  tau={agent.tau:.3f}  "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    csv_file.close()
    # Save all subagents at the top level (backwards compatible with existing runs)
    for i, sub in enumerate(agent.subagents):
        sub.save(os.path.join(cell_dir, f"subagent_{i}.pth"))
    # Also a sentinel "model.pth" so skip-if-exists logic matches other scripts
    with open(final_path, 'wb') as f:
        torch.save({'seed': seed, 'n_goals': n_goals}, f)
    # Mirror-save the final state as a tagged snapshot so evals can load it uniformly
    _save_deam_snapshot(agent, cell_dir, "final", {
        "episode": n_episodes - 1,
        "timestep": total_env_steps,
        "goal_rate": float(gr),
        "tau": float(agent.tau),
    })
    print(f"    Saved DEAM seed={seed}  final_goal_rate={100*gr:.1f}%  "
          f"best_goal_rate={100*best_goal_rate:.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="DEAM (Lewis & Miller 2023) baseline on continuous fofgn")
    p.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--n-goals", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--prune-delta", type=float, default=0.0)
    p.add_argument("--init-tau", type=float, default=1.0)
    p.add_argument("--tau-decay", type=float, default=None,
                   help="Per-episode tau multiplier; if unset, auto-computed to reach tau-floor at final episode.")
    p.add_argument("--tau-floor", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=1000,
                   help="Env steps before SAC updates begin (replay buffer warmup).")
    p.add_argument("--checkpoint-every-steps", type=int, default=50000,
                   help="Env-step interval for periodic checkpoint snapshots "
                        "(matches SARL continuous-fofgn convention).")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--quick", action="store_true",
                   help="Smoke test: 1 seed, 30 episodes")
    args = p.parse_args()

    if args.quick:
        args.seeds = [0]
        args.episodes = 30

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"deam_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== DEAM Continuous FoFGN Baseline ===")
    print(f"  Seeds:    {args.seeds}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Goals:    {args.n_goals}")
    print(f"  Device:   {DEVICE}")
    print(f"  Output:   {output_dir}")
    print()

    for seed in args.seeds:
        print(f"--- DEAM seed={seed} ---")
        train(seed, args.episodes, output_dir,
              n_goals=args.n_goals, max_steps=args.max_steps,
              prune_delta=args.prune_delta, init_tau=args.init_tau,
              tau_decay=args.tau_decay, tau_floor=args.tau_floor,
              warmup_steps=args.warmup_steps,
              checkpoint_every_steps=args.checkpoint_every_steps)


if __name__ == "__main__":
    main()
