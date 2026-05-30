"""
Standalone DQN agent for discrete-action environments.

Architecture: obs_dim → 64 → 64 → action_dim
Compatible with any discrete-action gymnasium-style environment.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


class _QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """
    DQN agent with ε-greedy exploration and experience replay.

    Args:
        obs_dim: Observation dimensionality.
        action_dim: Number of discrete actions.
        lr: Adam learning rate.
        gamma: Discount factor.
        batch_size: Minibatch size for updates.
        memory_size: Replay buffer capacity.
        epsilon_start: Initial exploration rate.
        epsilon_end: Minimum exploration rate.
        epsilon_decay: Multiplicative decay per update step.
        target_update: Update target network every N gradient steps.
    """

    def __init__(
        self,
        obs_dim: int = 13,
        action_dim: int = 4,
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        memory_size: int = 10_000,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        target_update: int = 10,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.steps_done = 0

        self.memory: deque = deque(maxlen=memory_size)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = _QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net = _QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def select_action(self, obs, greedy: bool = False) -> int:
        obs = np.array(obs, dtype=np.float32)
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return int(self.policy_net(obs_t).argmax().item())

    def store(self, transition: tuple) -> None:
        """Store (obs, action, reward, next_obs, done)."""
        self.memory.append(transition)

    def update(self) -> None:
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)

        obs_t      = torch.FloatTensor(np.array(obs)).to(self.device)
        actions_t  = torch.LongTensor(np.array(actions)).to(self.device)
        rewards_t  = torch.FloatTensor(np.array(rewards)).to(self.device)
        next_obs_t = torch.FloatTensor(np.array(next_obs)).to(self.device)
        dones_t    = torch.FloatTensor(np.array(dones)).to(self.device)

        current_q = self.policy_net(obs_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs_t).max(1)[0]
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.steps_done += 1
        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str) -> None:
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str) -> None:
        self.policy_net.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self.policy_net.eval()

    def get_memory(self) -> list:
        return list(self.memory)

    def freeze(self) -> None:
        """Set epsilon=0 for greedy evaluation (no further gradient updates)."""
        self.epsilon = 0.0
