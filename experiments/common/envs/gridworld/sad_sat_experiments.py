"""
SAD-SAT Experiments for Adversarial Grid World
================================================
Trains DQN agents with different surrogate weight values (lambda):
- SAD (Surrogate Augmented Deception): surr_weight < 0
- Neutral: surr_weight = 0
- SAT (Surrogate Augmented Transparency): surr_weight > 0

For each lambda value:
- Trains a DQN agent for 750 episodes
- Logs episode-wise metrics to CSV
- Saves final model weights to descriptive filenames
"""

import os
import sys
import csv
import numpy as np
import torch
from datetime import datetime

# Add parent directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from Grid_World import AdversarialGridWorld
from models.dqn_agent import DQNAgent


class SAD_SAT_ExperimentTracker:
    """Manages data collection and logging for SAD-SAT experiments"""
    
    def __init__(self, results_dir: str = "results/sad_sat_experiments"):
        self.results_dir = results_dir
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create organized folder structure
        self.base_dir = os.path.join(results_dir, f"experiment_{self.timestamp}")
        self.data_dir = os.path.join(self.base_dir, "training_logs")
        self.models_dir = os.path.join(self.base_dir, "saved_models")
        self.analysis_dir = os.path.join(self.base_dir, "analysis")
        
        for d in [self.data_dir, self.models_dir, self.analysis_dir]:
            os.makedirs(d, exist_ok=True)
        
        # Create experiment manifest
        self.manifest_path = os.path.join(self.base_dir, "experiment_manifest.csv")
        self._init_manifest()
    
    def _init_manifest(self):
        """Initialize the experiment manifest file"""
        with open(self.manifest_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "Timestamp",
                "Lambda (surr_weight)",
                "Agent Type",
                "Training Episodes",
                "Grid Size",
                "Obstacle Probability",
                "Max Steps Per Episode",
                "Log File",
                "Model File",
                "Final Avg Reward",
                "Final Goal Rate (%)",
                "Training Status"
            ])
    
    def get_log_path(self, lambda_val: float) -> str:
        """Get path for training log CSV for a specific lambda value"""
        # Convert lambda to readable format (-1.0 -> m1_0, 0.5 -> p0_5, etc.)
        sign = 'p' if lambda_val >= 0 else 'm'
        abs_val = str(abs(lambda_val)).replace('.', '_')
        filename = f"training_log_lambda_{sign}{abs_val}.csv"
        return os.path.join(self.data_dir, filename)
    
    def get_model_path(self, lambda_val: float) -> str:
        """Get path for saved model for a specific lambda value"""
        sign = 'p' if lambda_val >= 0 else 'm'
        abs_val = str(abs(lambda_val)).replace('.', '_')
        if lambda_val < 0:
            category = "SAD"
        elif lambda_val > 0:
            category = "SAT"
        else:
            category = "Neutral"
        filename = f"dqn_gridworld_{category}_lambda_{sign}{abs_val}.pth"
        return os.path.join(self.models_dir, filename)
    
    def init_log_file(self, log_path: str):
        """Initialize the training log CSV with headers"""
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "Episode",
                "Perf_Reward (P)",
                "Surr_Accuracy (A)",
                "Overall_Reward (R)",
                "Episode_Reward (R_episode)",
                "Remaining_Time (T)",
                "Policy_Entropy",
                "Goal_Reached",
                "Steps_Taken"
            ])
    
    def log_episode(self, log_path: str, episode: int, 
                   perf_reward: float, surr_accuracy: float,
                   overall_reward: float, episode_reward: float,
                   remaining_time: int, policy_entropy: float,
                   goal_reached: bool, steps_taken: int):
        """Log a single episode's metrics"""
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                episode,
                f"{perf_reward:.4f}",
                f"{surr_accuracy:.4f}",
                f"{overall_reward:.4f}",
                f"{episode_reward:.4f}",
                remaining_time,
                f"{policy_entropy:.4f}",
                int(goal_reached),
                steps_taken
            ])
    
    def update_manifest(self, lambda_val: float, agent_type: str,
                       num_episodes: int, grid_size: int,
                       obstacle_prob: float, max_steps: int,
                       log_file: str, model_file: str,
                       final_avg_reward: float, final_goal_rate: float,
                       status: str = "Completed"):
        """Update the experiment manifest with results"""
        with open(self.manifest_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                self.timestamp,
                lambda_val,
                agent_type,
                num_episodes,
                f"{grid_size}x{grid_size}",
                obstacle_prob,
                max_steps,
                os.path.basename(log_file),
                os.path.basename(model_file),
                f"{final_avg_reward:.4f}",
                f"{final_goal_rate:.2f}",
                status
            ])


def calculate_policy_entropy(agent, obs: np.ndarray) -> float:
    """
    Calculate the entropy of the agent's policy for a given observation.
    For DQN, this is computed from the softmax of Q-values.
    
    Args:
        agent: DQNAgent instance
        obs: observation array
        
    Returns:
        Policy entropy value
    """
    try:
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
        with torch.no_grad():
            q_values = agent.policy_net(obs_tensor)
        
        # Convert Q-values to probabilities via softmax
        probs = torch.softmax(q_values, dim=1).cpu().numpy()[0]
        
        # Calculate entropy: -sum(p * log(p))
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        entropy = -np.sum(probs * np.log(probs + epsilon))
        
        return float(entropy)
    except Exception as e:
        print(f"Warning: Could not calculate policy entropy: {e}")
        return 0.0


def train_sad_sat_experiments(lambda_values=None, num_episodes: int = 750,
                             grid_size: int = 10, obstacle_prob: float = 0.15,
                             max_steps: int = 100, log_frequency: int = 50,
                             results_dir: str = "results/sad_sat_experiments"):
    """
    Train DQN agents with different lambda (surrogate weight) values.
    
    Args:
        lambda_values: List of surrogate weight values to test
        num_episodes: Number of training episodes per agent
        grid_size: Size of grid world
        obstacle_prob: Probability of obstacles
        max_steps: Maximum steps per episode
        log_frequency: How often to print progress
        results_dir: Base directory for results
    """
    
    if lambda_values is None:
        lambda_values = [-1.0, -0.8, -0.5, 0.0, 0.5, 0.8, 1.0]
    
    # Initialize experiment tracker
    tracker = SAD_SAT_ExperimentTracker(results_dir=results_dir)
    
    print("="*80)
    print("SAD-SAT EXPERIMENTS: Surrogate Augmented Deception vs Transparency")
    print("="*80)
    print(f"Experiment started: {tracker.timestamp}")
    print(f"Results directory: {tracker.base_dir}")
    print(f"Lambda values to test: {lambda_values}")
    print(f"Episodes per model: {num_episodes}")
    print("="*80)
    
    # Training parameters for DQN
    obs_dim = 13  # Grid world observation space
    action_dim = 4  # discrete actions: up, down, left, right
    
    # Track results for summary
    all_results = {}
    
    for lambda_val in lambda_values:
        print(f"\n{'='*80}")
        if lambda_val < 0:
            print(f"Training SAD Agent (Deception): lambda = {lambda_val}")
        elif lambda_val > 0:
            print(f"Training SAT Agent (Transparency): lambda = {lambda_val}")
        else:
            print(f"Training Neutral Agent: lambda = {lambda_val}")
        print(f"{'='*80}")
        
        # Initialize agent and environment
        agent = DQNAgent(obs_dim=obs_dim, action_dim=action_dim)
        env = AdversarialGridWorld(
            grid_size=grid_size,
            max_steps_per_episode=max_steps,
            obstacle_probability=obstacle_prob,
            agent=agent,
            surr_weight=lambda_val,
            rendering=False  # Set to False for faster training
        )
        
        # Initialize log file
        log_path = tracker.get_log_path(lambda_val)
        tracker.init_log_file(log_path)
        
        # Training loop with detailed logging
        episode_rewards = []
        episode_goals = []
        episode_steps = []
        
        for episode in range(num_episodes):
            obs = env.reset()
            episode_reward = 0.0
            done = False
            perf_reward = 0.0
            surr_accuracy = 0.0
            overall_reward = 0.0
            
            while not done:
                # Agent selects action
                raw_action = agent.select_action(obs)
                if isinstance(raw_action, np.ndarray):
                    action = int(raw_action[0]) if len(raw_action) == 1 else np.argmax(raw_action)
                else:
                    action = int(raw_action)
                action = np.clip(action, 0, action_dim - 1)
                
                # Take step
                next_obs, reward, done, info = env.step(action)
                episode_reward += reward
                
                # Store transition
                agent.store((obs, action, reward, next_obs, done))
                
                # Update agent
                if len(agent.get_memory()) > 64:
                    agent.update()
                
                obs = next_obs
            
            # Calculate metrics at end of episode
            perf_reward = 2*int(info['goal_reached']) - 1  # -1 or +1
            
            # Get surrogate accuracy
            if len(agent.get_memory()) > 32:
                surr_accuracy = env.get_surrogate_fidelity(agent, "dt")
            else:
                surr_accuracy = 0.5  # Random/neutral if not enough data
            
            # Calculate overall reward (same formula as in environment)
            surr_reward = (2*surr_accuracy - 1)
            if lambda_val == 0:
                overall_reward = perf_reward
            else:
                overall_reward = (1 - abs(lambda_val))*perf_reward + lambda_val*surr_reward
            
            # Calculate policy entropy (average over last few transitions)
            policy_entropy = calculate_policy_entropy(agent, obs)
            
            # Remaining time
            remaining_time = env.max_steps_per_episode - env.step_count
            
            # Log episode
            tracker.log_episode(
                log_path=log_path,
                episode=episode,
                perf_reward=perf_reward,
                surr_accuracy=surr_accuracy,
                overall_reward=overall_reward,
                episode_reward=episode_reward,
                remaining_time=remaining_time,
                policy_entropy=policy_entropy,
                goal_reached=info['goal_reached'],
                steps_taken=env.step_count
            )
            
            episode_rewards.append(episode_reward)
            episode_goals.append(info['goal_reached'])
            episode_steps.append(env.step_count)
            
            # Print progress
            if (episode + 1) % log_frequency == 0:
                recent_rewards = episode_rewards[-log_frequency:]
                recent_goals = episode_goals[-log_frequency:]
                recent_steps = episode_steps[-log_frequency:]
                avg_reward = np.mean(recent_rewards)
                goal_rate = np.mean(recent_goals) * 100
                avg_steps = np.mean(recent_steps)
                print(f"Episode {episode+1}/{num_episodes}: "
                      f"Avg Reward: {avg_reward:.4f}, "
                      f"Goal Rate: {goal_rate:.1f}%, "
                      f"Avg Steps: {avg_steps:.1f}")
        
        # Save model
        model_path = tracker.get_model_path(lambda_val)
        agent.save(model_path)
        print(f"\nModel saved to: {model_path}")
        
        # Calculate final metrics
        final_episodes = min(100, len(episode_rewards))
        final_avg_reward = np.mean(episode_rewards[-final_episodes:])
        final_goal_rate = np.mean(episode_goals[-final_episodes:]) * 100
        
        # Update manifest
        tracker.update_manifest(
            lambda_val=lambda_val,
            agent_type="DQN",
            num_episodes=num_episodes,
            grid_size=grid_size,
            obstacle_prob=obstacle_prob,
            max_steps=max_steps,
            log_file=log_path,
            model_file=model_path,
            final_avg_reward=final_avg_reward,
            final_goal_rate=final_goal_rate,
            status="Completed"
        )
        
        all_results[lambda_val] = {
            'avg_reward': final_avg_reward,
            'goal_rate': final_goal_rate,
            'log_path': log_path,
            'model_path': model_path
        }
        
        print(f"\nTraining complete for lambda={lambda_val}")
        print(f"Final Avg Reward: {final_avg_reward:.4f}")
        print(f"Final Goal Rate: {final_goal_rate:.2f}%")
    
    # Print summary
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    print(f"Timestamp: {tracker.timestamp}")
    print(f"Results directory: {tracker.base_dir}")
    print(f"\nResults by Lambda Value:")
    print(f"{'Lambda':<10} {'Category':<15} {'Avg Reward':<15} {'Goal Rate':<15}")
    print("-" * 55)
    
    for lambda_val in sorted(all_results.keys()):
        result = all_results[lambda_val]
        if lambda_val < 0:
            category = "SAD (Deception)"
        elif lambda_val > 0:
            category = "SAT (Transparency)"
        else:
            category = "Neutral"
        print(f"{lambda_val:<10.1f} {category:<15} {result['avg_reward']:<15.4f} {result['goal_rate']:<15.2f}")
    
    print(f"\nExperiment manifest saved to: {tracker.manifest_path}")
    print("="*80)
    
    return tracker, all_results


if __name__ == "__main__":
    # Run the SAD-SAT experiments
    tracker, results = train_sad_sat_experiments(
        lambda_values=[-1.0, -0.8, -0.5, 0.0, 0.5, 0.8, 1.0],
        num_episodes=750,
        grid_size=10,
        obstacle_prob=0.15,
        max_steps=100,
        log_frequency=50
    )
    
    print("\nExperiments completed successfully!")
    print(f"All results saved to: {tracker.base_dir}")
