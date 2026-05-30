import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from .rl_agent import RLAgent
from collections import deque

class DQN(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class DQNAgent(RLAgent):
    def __init__(self, obs_dim=8, action_dim=2, lr=1e-3, gamma=0.99, batch_size=64, memory_size=10000, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995, target_update=10):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.memory = deque(maxlen=memory_size)
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy_net = DQN(obs_dim, action_dim).to(self.device)
        self.target_net = DQN(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.steps_done = 0

    def select_action(self, obs):
        obs = np.array(obs, dtype=np.float32)
        if np.random.rand() < self.epsilon:
            # Random discrete action for grid world
            return np.random.randint(0, self.action_dim)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(obs_tensor)
            action = q_values.argmax().item()  # Select action with highest Q-value
        return action

    def store(self, transition):
        self.memory.append(transition)

    def update(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        obs = torch.FloatTensor(np.array(obs)).to(self.device)
        actions = torch.LongTensor(np.array(actions)).to(self.device)  # Use LongTensor for discrete actions
        rewards = torch.FloatTensor(np.array(rewards)).to(self.device)
        next_obs = torch.FloatTensor(np.array(next_obs)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).to(self.device)
        
        # Current Q values for the actions taken
        q_values = self.policy_net(obs)
        current_q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Next Q values for Double DQN (or regular DQN)
        with torch.no_grad():
            next_q_values = self.target_net(next_obs)
            max_next_q_values = next_q_values.max(1)[0]
            target_q_values = rewards + (self.gamma * max_next_q_values * (1 - dones))
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Epsilon decay
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # Update target network
        self.steps_done += 1
        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.policy_net.to(self.device)

    def get_memory(self):
        """Return the current memory as a list of transitions."""
        return list(self.memory)