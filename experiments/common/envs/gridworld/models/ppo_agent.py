import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from .rl_agent import RLAgent
from torch.distributions import Normal

class Memory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.observations = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.next_observations = []

    def store(self, obs, action, logprob, reward, next_obs, done):
        self.observations.append(obs)
        self.actions.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.next_observations.append(next_obs)
        self.is_terminals.append(done)

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim)
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self):
        raise NotImplementedError

    def act(self, obs):
        obs = torch.FloatTensor(obs)
        mu = self.actor(obs)
        std = self.log_std.exp()
        dist = Normal(mu, std)
        action = dist.sample()
        logprob = dist.log_prob(action).sum()
        return action.detach().numpy(), logprob.detach().item()

    def evaluate(self, obs, action):
        mu = self.actor(obs)
        std = self.log_std.exp()
        dist = Normal(mu, std)
        logprobs = dist.log_prob(action).sum(dim=1)
        entropy = dist.entropy().sum(dim=1)
        state_value = self.critic(obs).squeeze(-1)
        return logprobs, state_value, entropy

class PPOAgent(RLAgent):
    def __init__(self, obs_dim=12, action_dim=2, lr=3e-4, gamma=0.99, eps_clip=0.2, k_epochs=4):
        self.policy = ActorCritic(obs_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = Memory()
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy.to(self.device)

    def select_action(self, obs):
        action, logprob = self.policy.act(obs)
        return action

    def store(self, transition):
        obs, action, reward, next_obs, done = transition
        # For PPO, we need logprob, so recompute it for now
        action = np.array(action)
        obs_tensor = torch.FloatTensor(obs)
        mu = self.policy.actor(obs_tensor)
        std = self.policy.log_std.exp()
        dist = Normal(mu, std)
        logprob = dist.log_prob(torch.FloatTensor(action)).sum().item()
        self.memory.store(obs, action, logprob, reward, next_obs, done)

    def update(self):
        # Convert memory to tensors efficiently
        obs = torch.FloatTensor(np.array(self.memory.observations)).to(self.device)
        actions = torch.FloatTensor(np.array(self.memory.actions)).to(self.device)
        old_logprobs = torch.FloatTensor(self.memory.logprobs).to(self.device)
        rewards = self.memory.rewards
        dones = self.memory.is_terminals
        # Compute returns
        returns = []
        G = 0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            if done:
                G = 0
            G = reward + self.gamma * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns).to(self.device)
        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        # PPO update
        for _ in range(self.k_epochs):
            logprobs, state_values, entropy = self.policy.evaluate(obs, actions)
            ratios = torch.exp(logprobs - old_logprobs)
            advantages = returns - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2).mean() + 0.5 * (returns - state_values).pow(2).mean() - 0.01 * entropy.mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        self.memory.clear()

    def save(self, path):
        """Save the policy network weights to a file."""
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        """Load the policy network weights from a file."""
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        self.policy.to(self.device)

    def get_memory(self):
        """Return the current memory as a list of transitions."""
        mem = []
        for i in range(len(self.memory.observations)):
            mem.append((self.memory.observations[i], 
                   self.memory.actions[i], 
                   self.memory.rewards[i], 
                   self.memory.next_observations[i], 
                   self.memory.is_terminals[i]))
        return mem