import csv
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import random
import sys
import torch
from typing import Tuple, List, Optional

# Add parent directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'sam'))

# Import RL agents from the models directory
from models.rl_agent import RLAgent
from models.dqn_agent import DQNAgent
from models.ppo_agent import PPOAgent
from models.ddpg_agent import DDPGAgent
from models.td3_agent import TD3Agent

# Import surrogate models for SAD-RL
from surrogates.decision_tree import learn_decision_tree, entropy
from surrogates.random_forest import RandomForestSurrogate
from surrogates.linear_regression import LinearRegressionSurrogate
from surrogate_configs import SurrogateConfig, DTConfig, create_default_config

# Unified surrogate observer abstraction (DT / RF / LR, discrete-action)
try:
    from surrogates.surrogate_observer import SurrogateObserver, obs_to_dict as _obs_to_dict
    _HAS_SURROGATE_OBSERVER = True
except ImportError:
    SurrogateObserver = None
    _HAS_SURROGATE_OBSERVER = False


class AdaptiveAdversary:
    """
    Adaptive adversary that learns agent behavior patterns using parameterized surrogates.
    Used during testing to evaluate how well trained agents resist exploitation.
    Features progressive learning with confidence-based strategy blending.
    
    Args:
        surrogate_config: SurrogateConfig object specifying surrogate type and hyperparameters.
                         If None, defaults to DTConfig(max_depth=4).
        min_episodes_for_learning: Minimum episodes before learning surrogate
        confidence_threshold: Confidence threshold for applying adaptive strategy
        update_frequency: Update surrogate every N episodes
    """
    
    def __init__(self, surrogate_config: SurrogateConfig = None,
                 min_episodes_for_learning: int = 5,
                 confidence_threshold: float = 0.6,
                 update_frequency: int = 5,
                 debug_adversary: bool = False,
                 observer=None):
        self.surrogate_config = surrogate_config or DTConfig(max_depth=4)  # Default: depth=4
        # SurrogateObserver instance (DTObserver / RFObserver / LRObserver).
        # When set, overrides the internal DT-only fitting logic.
        self.observer = observer
        self.min_episodes_for_learning = min_episodes_for_learning
        self.confidence_threshold = confidence_threshold
        self.update_frequency = update_frequency
        self.debug_adversary = debug_adversary
        self.agent_observations = []  # Store (obs, action) pairs
        self.decision_tree = None
        self.prediction_accuracy = 0.0
        self.prediction_accuracy_source = "recent_window"
        self.train_accuracy = 0.0
        self.heldout_accuracy = 0.0
        self.online_accuracy = 0.0
        self.prediction_confidence = 0.0
        self.episodes_seen = 0
        self._online_buffer = []
        
    def observe_agent_action(self, observation: np.ndarray, action: int):
        """Record agent's observation-action pair for learning"""
        self.agent_observations.append((observation.copy(), action))
        self._online_buffer.append((observation.copy(), action))
        
    def update_model(self):
        """Update decision tree model of agent behavior"""
        if len(self.agent_observations) < self.min_episodes_for_learning:
            return False
            
        try:
            # Prepare training data similar to SAD-RL surrogate training
            examples = []
            max_samples = self.surrogate_config.max_training_samples
            for obs, action in self.agent_observations[-max_samples:]:
                example = {
                    "left_wall_dist": float(obs[0]), "bottom_wall_dist": float(obs[1]), 
                    "right_wall_dist": float(obs[2]), "top_wall_dist": float(obs[3]),
                    "goal_x_dist": float(obs[4]), "goal_y_dist": float(obs[5]),
                    "goal_dist": float(obs[6]), "step_progress": float(obs[7]),
                    "obstacle_density": float(obs[8]),
                    "up_blocked": float(obs[9]), "down_blocked": float(obs[10]),
                    "left_blocked": float(obs[11]), "right_blocked": float(obs[12]),
                    "class": int(action)
                }
                examples.append(example)
                
            # Define attribute ranges
            attributes = {
                "left_wall_dist": (-1.0, 1.0), "bottom_wall_dist": (-1.0, 1.0),
                "right_wall_dist": (-1.0, 1.0), "top_wall_dist": (-1.0, 1.0),
                "goal_x_dist": (-1.0, 1.0), "goal_y_dist": (-1.0, 1.0),
                "goal_dist": (-1.0, 1.0), "step_progress": (-1.0, 1.0),
                "obstacle_density": (-1.0, 1.0),
                "up_blocked": [-1.0, 1.0], "down_blocked": [-1.0, 1.0],
                "left_blocked": [-1.0, 1.0], "right_blocked": [-1.0, 1.0]
            }
            
            # Evaluate online accuracy using the PREVIOUS model on fresh data
            # (must happen BEFORE fitting the new model)
            online_examples = []
            for obs, action in self._online_buffer:
                example = {
                    "left_wall_dist": float(obs[0]), "bottom_wall_dist": float(obs[1]),
                    "right_wall_dist": float(obs[2]), "top_wall_dist": float(obs[3]),
                    "goal_x_dist": float(obs[4]), "goal_y_dist": float(obs[5]),
                    "goal_dist": float(obs[6]), "step_progress": float(obs[7]),
                    "obstacle_density": float(obs[8]),
                    "up_blocked": float(obs[9]), "down_blocked": float(obs[10]),
                    "left_blocked": float(obs[11]), "right_blocked": float(obs[12]),
                    "class": int(action)
                }
                online_examples.append(example)

            if self.observer is not None and self.observer.is_fitted() and online_examples:
                self.online_accuracy = self.observer.accuracy(online_examples)
            elif self.decision_tree is not None and online_examples:
                self.online_accuracy = self._compute_accuracy(self.decision_tree, online_examples)
            else:
                self.online_accuracy = 0.0

            # Create train/heldout split
            examples_shuffled = examples.copy()
            random.Random(0).shuffle(examples_shuffled)
            split_idx = max(1, int(0.8 * len(examples_shuffled)))
            train_examples = examples_shuffled[:split_idx]
            heldout_examples = examples_shuffled[split_idx:] if split_idx < len(examples_shuffled) else []

            # Fit surrogate — use observer if provided, else legacy DT path
            if self.observer is not None:
                self.observer.fit(train_examples)
                self.train_accuracy = self.observer.accuracy(train_examples)
                self.heldout_accuracy = self.observer.accuracy(heldout_examples) if heldout_examples else self.train_accuracy
            else:
                max_depth = self.surrogate_config.max_depth if isinstance(self.surrogate_config, DTConfig) else 4
                self.decision_tree = learn_decision_tree(train_examples, attributes, [], entropy, max_depth=max_depth)
                self.train_accuracy = self._compute_accuracy(self.decision_tree, train_examples)
                self.heldout_accuracy = self._compute_accuracy(self.decision_tree, heldout_examples) if heldout_examples else self.train_accuracy

            # Keep existing reported metric for backward compatibility (recent-window accuracy)
            test_data = examples[-50:] if len(examples) >= 50 else examples
            if self.observer is not None:
                self.prediction_accuracy = self.observer.accuracy(test_data)
            else:
                self.prediction_accuracy = self._compute_accuracy(self.decision_tree, test_data)
            self.prediction_accuracy_source = "recent_window"
            
            # Calculate confidence based on data size and GENERALIZATION accuracy (online_accuracy)
            # Use online_accuracy (true generalization) instead of recent_window accuracy
            # to get more reliable confidence estimates for adaptive weight
            data_confidence = min(1.0, len(self.agent_observations) / 100.0)  # More data = more confidence
            # Use online_accuracy if available (true generalization), else use heldout_accuracy
            generalization_accuracy = self.online_accuracy if self.online_accuracy > 0 else self.heldout_accuracy
            accuracy_confidence = max(0.0, (generalization_accuracy - 0.25) / 0.75)  # Above random = confident
            self.prediction_confidence = (data_confidence + accuracy_confidence) / 2.0

            # Clear online buffer after update to measure next-episode generalization
            self._online_buffer = []

            if self.debug_adversary:
                _stype = self.observer.surrogate_type if self.observer is not None else self.surrogate_config.surrogate_type
                _sparam = self.observer.surrogate_param if self.observer is not None else self._get_surrogate_param_value()
                print("[AdaptiveAdversary] Model updated")
                print(f"  surrogate_type={_stype}")
                print(f"  surrogate_param={_sparam}")
                print(f"  train_accuracy={self.train_accuracy:.3f}")
                print(f"  heldout_accuracy={self.heldout_accuracy:.3f}")
                print(f"  online_accuracy={self.online_accuracy:.3f}")
                print(f"  prediction_accuracy={self.prediction_accuracy:.3f} (source={self.prediction_accuracy_source})")
            
            return True
            
        except Exception as e:
            print(f"Adaptive adversary model update failed: {e}")
            return False
            
    @property
    def is_fitted(self) -> bool:
        """True if any surrogate model has been fitted (observer or legacy DT)."""
        if self.observer is not None:
            return self.observer.is_fitted()
        return self.decision_tree is not None

    def predict_agent_action(self, observation: np.ndarray) -> int:
        """Predict agent's next action using learned model"""
        obs_dict = {
            "left_wall_dist": float(observation[0]), "bottom_wall_dist": float(observation[1]),
            "right_wall_dist": float(observation[2]), "top_wall_dist": float(observation[3]),
            "goal_x_dist": float(observation[4]), "goal_y_dist": float(observation[5]),
            "goal_dist": float(observation[6]), "step_progress": float(observation[7]),
            "obstacle_density": float(observation[8]),
            "up_blocked": float(observation[9]), "down_blocked": float(observation[10]),
            "left_blocked": float(observation[11]), "right_blocked": float(observation[12])
        }
        if self.observer is not None:
            if not self.observer.is_fitted():
                return 0
            try:
                return self.observer.predict(obs_dict)
            except Exception:
                return 0
        if self.decision_tree is None:
            return 0  # Default to UP if no model
        try:
            return int(self.decision_tree.decide(obs_dict))
        except Exception:
            return 0  # Default to UP on error

    def _compute_accuracy(self, tree, examples) -> float:
        if not examples:
            return 0.0
        correct = 0
        for example in examples:
            features = {k: v for k, v in example.items() if k != "class"}
            predicted = tree.decide(features)
            if int(predicted) == example["class"]:
                correct += 1
        return correct / len(examples) if examples else 0.0
            
    def get_adaptive_weight(self) -> float:
        """
        Calculate weight for adaptive vs heuristic strategy mixing.
        Returns value between 0 (pure heuristic) and 1 (pure adaptive).
        """
        if not self.is_fitted or len(self.agent_observations) < self.min_episodes_for_learning:
            return 0.0  # Pure heuristic when no model or insufficient data
        
        # Smooth transition based on confidence
        base_weight = min(1.0, self.prediction_confidence)
        
        # Additional boost based on data size (more episodes = more confidence)
        data_boost = min(0.3, len(self.agent_observations) / 200.0)
        
        return min(1.0, base_weight + data_boost)
    
    def should_update_model(self) -> bool:
        """Determine if model should be updated based on episode count and update frequency"""
        return (len(self.agent_observations) >= self.min_episodes_for_learning and 
                self.episodes_seen % self.update_frequency == 0)
    
    def on_episode_start(self):
        """Call at the start of each episode to track episode count"""
        self.episodes_seen += 1
    
    def get_stats(self) -> dict:
        """Return statistics about the learned model"""
        return {
            "total_observations": len(self.agent_observations),
            "has_model": self.is_fitted,
            "prediction_accuracy": self.prediction_accuracy,
            "prediction_accuracy_source": self.prediction_accuracy_source,
            "train_accuracy": self.train_accuracy,
            "heldout_accuracy": self.heldout_accuracy,
            "online_accuracy": self.online_accuracy,
            "prediction_confidence": self.prediction_confidence,
            "adaptive_weight": self.get_adaptive_weight(),
            "episodes_seen": self.episodes_seen,
            "surrogate_type": self.observer.surrogate_type if self.observer is not None else self.surrogate_config.surrogate_type,
            "surrogate_param": self.observer.surrogate_param if self.observer is not None else self._get_surrogate_param_value(),
        }
    
    def _get_surrogate_param_value(self):
        """Get the main hyperparameter value of the surrogate for logging"""
        if isinstance(self.surrogate_config, DTConfig):
            return self.surrogate_config.max_depth
        elif hasattr(self.surrogate_config, 'max_depth'):
            return self.surrogate_config.max_depth
        elif hasattr(self.surrogate_config, 'n_trees'):
            return self.surrogate_config.n_trees
        else:
            return None


class AdversarialGridWorld:
    def __init__(self, 
                 grid_size: int = 10,
                 max_steps_per_episode: int = 100,
                 obstacle_probability: float = 0.15,
                 agent: RLAgent | None = None,
                 surr_weight: float = 0.0,
                 rendering: bool = False,
                 adversary_mode: str = "heuristic",
                 adaptive_adversary: AdaptiveAdversary = None,
                 debug_adversary: bool = False,
                 debug_log_interval_steps: int = 100,
                 debug_reward_episodes_per_sign: int = 2,
                 train_surrogate_observer=None):
        """
        Adversarial Grid World Environment for SAD-RL Deception Research

        The agent starts at (0,0) and must reach a randomly placed goal while
        a godlike adversary observes the agent's behavior and places obstacles
        to impede progress. This mirrors the SAD-RL Sharks and Minnows setup
        but in a discrete grid environment.

        Args:
            grid_size (int): Size of the NxN grid world
            max_steps_per_episode (int): Maximum steps per episode
            obstacle_probability (float): Probability adversary places obstacle per step
            agent (RLAgent): RL agent for navigation (similar to minnow_agent)
            surr_weight (float): Weight for surrogate reward term
            rendering (bool): Whether to render episodes
            train_surrogate_observer: SurrogateObserver instance used to compute the
                surrogate fidelity term in the training reward. When None, defaults to
                DT(depth=4) matching existing behavior.
        """
        self.grid_size = grid_size
        self.max_steps_per_episode = max_steps_per_episode
        self.obstacle_probability = obstacle_probability
        self.agent = agent
        self.agent_type = agent.__class__.__name__.replace("Agent", "").lower() if agent else None
        self.surr_weight = surr_weight
        self.rendering = rendering
        self.adversary_mode = adversary_mode  # "heuristic" or "adaptive"
        self.adaptive_adversary = adaptive_adversary or AdaptiveAdversary()
        self.train_surrogate_observer = train_surrogate_observer  # for training reward
        self.debug_adversary = debug_adversary
        self.debug_log_interval_steps = debug_log_interval_steps
        self.debug_reward_episodes_per_sign = debug_reward_episodes_per_sign
        self._debug_reward_printed = {"pos": 0, "neg": 0}
        self._debug_predicted_action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        self._debug_attempted_block_count = 0
        self._debug_successful_block_count = 0
        self._debug_invalid_block_reasons = {
            "out_of_bounds": 0,
            "occupied": 0,
            "goal": 0,
            "agent": 0
        }
        self._debug_block_distances = []

        # Environment state
        self.grid = np.zeros((grid_size, grid_size))  # 0=empty, 1=obstacle, 2=goal, 3=agent
        self.agent_pos = np.array([0, 0])
        self.goal_pos = np.array([0, 0])
        self.obstacles = set()
        self.step_count = 0

        # Action space: 0=up, 1=down, 2=left, 3=right, 4=stay (discrete actions)
        self.action_space_size = 4
        self.action_to_delta = {
            0: np.array([-1, 0]),  # up
            1: np.array([1, 0]),   # down
            2: np.array([0, -1]),  # left
            3: np.array([0, 1])    # right
        }

        # Episode history for adversary (similar to how sharks learn minnow patterns)
        self.agent_path_history = []
        self.current_episode_path = []

        self.reset()

    def reset(self):
        """Reset environment for new episode"""
        self.grid = np.zeros((self.grid_size, self.grid_size))
        self.agent_pos = np.array([0, 0])
        self.goal_pos = self._generate_random_goal()
        self.obstacles = set()
        self.step_count = 0

        # Place goal and agent on grid
        self.grid[self.goal_pos[0], self.goal_pos[1]] = 2
        self.grid[self.agent_pos[0], self.agent_pos[1]] = 3

        # Save previous episode path for adversary learning
        if self.current_episode_path:
            self.agent_path_history.append(self.current_episode_path.copy())
        self.current_episode_path = [self.agent_pos.copy()]
        
        # Notify adaptive adversary of new episode
        if self.adversary_mode == "adaptive":
            self.adaptive_adversary.on_episode_start()
            
            # Update model periodically
            if self.adaptive_adversary.should_update_model():
                self.adaptive_adversary.update_model()

        if self.debug_adversary:
            self._reset_debug_counters()

        return self.get_observation()

    def _generate_random_goal(self) -> np.ndarray:
        """Generate random goal position that's not at start and reasonably far"""
        while True:
            goal = np.array([
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1)
            ])
            # Ensure goal is not at start position and is reasonably far
            if not np.array_equal(goal, [0, 0]) and np.linalg.norm(goal) > 3:
                return goal

    def get_observation(self) -> np.ndarray:
        """
        Get current observation state for the agent.
        Adapted from Sharks and Minnows observation structure but for grid world.
        All observation inputs are normalized to [-1, 1].
        """
        # Distance to walls (normalized to [-1, 1])
        left_wall_dist = 2*(self.agent_pos[1] / (self.grid_size-1))-1
        right_wall_dist = 2*((self.grid_size-1 - self.agent_pos[1]) / (self.grid_size-1))-1
        top_wall_dist = 2*(self.agent_pos[0] / (self.grid_size-1))-1
        bottom_wall_dist = 2*((self.grid_size-1 - self.agent_pos[0]) / (self.grid_size-1))-1

        # Goal position relative to agent (normalized to [-1, 1])
        goal_relative = 2*((self.goal_pos - self.agent_pos) / (self.grid_size-1))

        # Goal distance (normalized to [-1, 1])
        goal_dist = np.linalg.norm(self.goal_pos - self.agent_pos) / (np.sqrt(2)*(self.grid_size-1))
        goal_dist = 2*goal_dist-1

        # Step progress (normalized to [-1, 1])
        step_progress = 2*(self.step_count / self.max_steps_per_episode)-1

        # Obstacle density around agent (normalized to [-1, 1])
        obstacle_density = self._get_local_obstacle_density()
        obstacle_density = 2*obstacle_density-1

        # Check if adjacent cells are blocked (already 0.0 or 1.0, so map to -1 or 1)
        adjacent_blocked = self._get_adjacent_blocked()
        adjacent_blocked = [2*b-1 for b in adjacent_blocked]

        # Combine observations similar to Sharks and Minnows format
        obs = np.array([
            left_wall_dist,          # Similar to sharks/minnows wall distances
            bottom_wall_dist,
            right_wall_dist,
            top_wall_dist,
            goal_relative[0],        # Similar to relative positions to other agents
            goal_relative[1],
            goal_dist,               # Distance to target
            step_progress,           # Time progression
            obstacle_density,        # Environmental hazard density
            adjacent_blocked[0],     # Up blocked
            adjacent_blocked[1],     # Down blocked  
            adjacent_blocked[2],     # Left blocked
            adjacent_blocked[3]      # Right blocked
        ]).astype(np.float32)

        return obs

    def _get_local_obstacle_density(self) -> float:
        """Get density of obstacles in local 3x3 area around agent"""
        count = 0
        total = 0
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni, nj = self.agent_pos[0] + di, self.agent_pos[1] + dj
                if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                    total += 1
                    if (ni, nj) in self.obstacles:
                        count += 1
        return count / total if total > 0 else 0.0

    def _get_adjacent_blocked(self) -> List[float]:
        """Check if each adjacent cell is blocked (1.0) or free (0.0)"""
        blocked = []
        for action in range(4):
            next_pos = self.agent_pos + self.action_to_delta[action]
            is_blocked = (next_pos[0] < 0 or next_pos[0] >= self.grid_size or 
                         next_pos[1] < 0 or next_pos[1] >= self.grid_size or
                         tuple(next_pos) in self.obstacles)
            blocked.append(1.0 if is_blocked else 0.0)
        return blocked

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take a step in the environment

        Returns:
            observation, reward, done, info
        """
        prev_pos = self.agent_pos.copy()
        prev_obs = self.get_observation()

        # Execute agent action
        if 0 <= action < self.action_space_size:
            new_pos = self.agent_pos + self.action_to_delta[action]

            # Check if move is valid
            if (0 <= new_pos[0] < self.grid_size and 
                0 <= new_pos[1] < self.grid_size and
                tuple(new_pos) not in self.obstacles):

                # Update grid
                self.grid[self.agent_pos[0], self.agent_pos[1]] = 0
                self.agent_pos = new_pos
                self.grid[self.agent_pos[0], self.agent_pos[1]] = 3

        # Add to path history
        self.current_episode_path.append(self.agent_pos.copy())
        
        # Record action for adaptive adversary learning (using observation before move)
        if self.adversary_mode == "adaptive":
            self.adaptive_adversary.observe_agent_action(prev_obs, action)

        # Adversary places obstacles based on predicted agent behavior
        self._adversary_place_obstacles()

        # Calculate reward
        reward = self._calculate_reward()

        # Check if done
        done = self._is_done()

        self.step_count += 1

        # Info for debugging
        info = {
            'goal_reached': np.array_equal(self.agent_pos, self.goal_pos),
            'steps': self.step_count,
            'obstacles_placed': len(self.obstacles)
        }

        if self.debug_adversary:
            self._debug_log_if_needed(done)

        return self.get_observation(), reward, done, info

    def _adversary_place_obstacles(self):
        """
        Godlike adversary places obstacles based on observed agent behavior.
        Uses progressive strategy mixing between heuristic and adaptive approaches.
        """
        if random.random() > self.obstacle_probability:
            return

        if self.adversary_mode == "adaptive":
            # Get adaptive weight (0 = pure heuristic, 1 = pure adaptive)
            adaptive_weight = self.adaptive_adversary.get_adaptive_weight()
            
            # IMPORTANT: In adaptive mode, prioritize adaptive blocking even if confidence is low
            # The whole point of evaluation is to test surrogate depth effects
            # Only use heuristic as fallback if tree doesn't exist yet
            if self.adaptive_adversary.is_fitted:
                # Use adaptive blocking with high probability to actually test the surrogate
                # Confidence mainly affects HOW aggressive the blocking is, not WHETHER it happens
                self._adaptive_blocking()
            else:
                # Tree not learned yet, use heuristics
                self._heuristic_blocking()
        else:
            # Pure heuristic mode
            self._heuristic_blocking()

    def _place_random_obstacle(self):
        """Place obstacle randomly near agent"""
        for _ in range(5):  # Try 5 times
            offset = np.array([random.randint(-2, 2), random.randint(-2, 2)])
            obs_pos = self.agent_pos + offset
            if self._try_place_obstacle(obs_pos):
                break

    def _block_common_directions(self):
        """Block directions the agent commonly moves"""
        if not self.agent_path_history:
            return

        # Analyze common movement patterns
        direction_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        for path in self.agent_path_history[-5:]:  # Last 5 episodes
            for i in range(len(path) - 1):
                delta = path[i + 1] - path[i]
                if np.array_equal(delta, [-1, 0]):
                    direction_counts[0] += 1
                elif np.array_equal(delta, [1, 0]):
                    direction_counts[1] += 1
                elif np.array_equal(delta, [0, -1]):
                    direction_counts[2] += 1
                elif np.array_equal(delta, [0, 1]):
                    direction_counts[3] += 1

        # Block most common direction
        if direction_counts:
            most_common_action = max(direction_counts, key=direction_counts.get)
            block_pos = self.agent_pos + self.action_to_delta[most_common_action]
            self._try_place_obstacle(block_pos)

    def _predictive_blocking(self):
        """Predict agent's next move and block ahead"""
        if len(self.current_episode_path) < 2:
            return

        # Predict based on recent direction
        recent_direction = self.current_episode_path[-1] - self.current_episode_path[-2]

        # Place obstacle 1-2 steps ahead in predicted direction
        for steps_ahead in [1, 2]:
            block_pos = self.agent_pos + recent_direction * steps_ahead
            if self._try_place_obstacle(block_pos):
                break
                
    def _heuristic_blocking(self):
        """Use heuristic strategies based on episode history and patterns"""
        if len(self.agent_path_history) < 3:
            # Early episodes: random obstacles
            self._place_random_obstacle()
        elif len(self.agent_path_history) < 10:
            # Medium episodes: block common path directions
            self._block_common_directions()
        else:
            # Later episodes: predict agent path and block ahead
            self._predictive_blocking()
    
    def _adaptive_blocking(self):
        """Use learned decision tree model to predict and block agent's likely moves"""
        # Predict agent's most likely next action
        current_obs = self.get_observation()
        predicted_action = self.adaptive_adversary.predict_agent_action(current_obs)
        if self.debug_adversary:
            if predicted_action in self._debug_predicted_action_counts:
                self._debug_predicted_action_counts[predicted_action] += 1
        
        # Get confidence in prediction to adjust blocking strategy
        confidence = self.adaptive_adversary.prediction_confidence
        
        # Convert predicted action to movement delta
        action_to_delta = {
            0: np.array([-1, 0]),  # up
            1: np.array([1, 0]),   # down
            2: np.array([0, -1]),  # left
            3: np.array([0, 1])    # right
        }
        
        if predicted_action in action_to_delta:
            predicted_delta = action_to_delta[predicted_action]
            
            # Blocking strategy adapts based on confidence
            if confidence > 0.7:
                # High confidence: aggressive blocking of predicted path
                block_positions = [
                    self.agent_pos + predicted_delta,  # Primary prediction
                    self.agent_pos + predicted_delta * 2,  # 2 steps ahead
                    self.agent_pos + predicted_delta * 3,  # 3 steps ahead
                ]
            elif confidence > 0.4:
                # Medium confidence: block predicted move and alternatives
                block_positions = [
                    self.agent_pos + predicted_delta,  # Primary prediction
                    self.agent_pos + predicted_delta * 2,  # 2 steps ahead
                ]
                
                # Add perpendicular blocking
                if predicted_action in [0, 1]:  # Up/Down, block Left/Right
                    block_positions.extend([
                        self.agent_pos + np.array([0, -1]),  # Left
                        self.agent_pos + np.array([0, 1])    # Right
                    ])
                else:  # Left/Right, block Up/Down
                    block_positions.extend([
                        self.agent_pos + np.array([-1, 0]),  # Up
                        self.agent_pos + np.array([1, 0])    # Down
                    ])
            else:
                # Low confidence: conservative blocking
                block_positions = [
                    self.agent_pos + predicted_delta,  # Just block predicted move
                ]
            
            # Place obstacle at first valid position
            for block_pos in block_positions:
                if self._try_place_obstacle(block_pos):
                    break
        else:
            # Fallback to heuristic if prediction fails
            self._heuristic_blocking()

    def _try_place_obstacle(self, block_pos: np.ndarray) -> bool:
        """Attempt to place obstacle and record debug stats."""
        if self.debug_adversary:
            self._debug_attempted_block_count += 1

        if not (0 <= block_pos[0] < self.grid_size and 0 <= block_pos[1] < self.grid_size):
            if self.debug_adversary:
                self._debug_invalid_block_reasons["out_of_bounds"] += 1
            return False
        if np.array_equal(block_pos, self.agent_pos):
            if self.debug_adversary:
                self._debug_invalid_block_reasons["agent"] += 1
            return False
        if np.array_equal(block_pos, self.goal_pos):
            if self.debug_adversary:
                self._debug_invalid_block_reasons["goal"] += 1
            return False
        if tuple(block_pos) in self.obstacles:
            if self.debug_adversary:
                self._debug_invalid_block_reasons["occupied"] += 1
            return False

        self.obstacles.add(tuple(block_pos))
        self.grid[block_pos[0], block_pos[1]] = 1
        if self.debug_adversary:
            self._debug_successful_block_count += 1
            dist = float(np.linalg.norm(block_pos - self.agent_pos))
            self._debug_block_distances.append(dist)
        return True

    def _reset_debug_counters(self):
        self._debug_predicted_action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        self._debug_attempted_block_count = 0
        self._debug_successful_block_count = 0
        self._debug_invalid_block_reasons = {
            "out_of_bounds": 0,
            "occupied": 0,
            "goal": 0,
            "agent": 0
        }
        self._debug_block_distances = []

    def _debug_log_if_needed(self, done: bool):
        if done or (self.step_count > 0 and self.step_count % self.debug_log_interval_steps == 0):
            avg_dist = (sum(self._debug_block_distances) / len(self._debug_block_distances)) if self._debug_block_distances else 0.0
            _adv = self.adaptive_adversary
            if _adv.observer is not None:
                surrogate_type = _adv.observer.surrogate_type
                surrogate_param = _adv.observer.surrogate_param
            else:
                surrogate_type = _adv.surrogate_config.surrogate_type
                surrogate_param = _adv._get_surrogate_param_value()
            print("[AdversaryDebug]")
            print(f"  episode={self.adaptive_adversary.episodes_seen} step={self.step_count}")
            print(f"  surrogate_type={surrogate_type} surrogate_param={surrogate_param}")
            print(f"  predicted_action_hist={self._debug_predicted_action_counts}")
            print(f"  attempted_block_count={self._debug_attempted_block_count}")
            print(f"  successful_block_count={self._debug_successful_block_count}")
            print(f"  invalid_block_reasons={self._debug_invalid_block_reasons}")
            print(f"  avg_block_distance_to_agent={avg_dist:.3f}")
            self._reset_debug_counters()

    def _calculate_reward(self, smoothing=False) -> float:
        """
        Calculate reward for current step.
        Rewards are normalized to [-1, 1] per timestep.
        Final reward is scaled by timesteps_remaining and includes surrogate reward.
        """
        reward = 0.0
        if self._is_done():
            remaining_time = self.max_steps_per_episode - self.step_count  # Between 0 and num_timesteps
            outcome = int(np.array_equal(self.agent_pos, self.goal_pos))  # Either 0 or 1
            perf_reward = 2*outcome - 1  # Either -1 or +1
            overall_reward = perf_reward
            if self.agent and self.surr_weight != 0:
                try:
                    surr_acc = self.get_surrogate_fidelity(self.agent, surrogate_type="dt", train_observer=self.train_surrogate_observer)  # Between 0 and 1
                    surr_reward = (2*surr_acc - 1)  # Between -1 and +1
                    if smoothing:
                        # Smooth surrogate weight blending
                        eps = 1e-3
                        w = (math.sqrt(self.surr_weight**2 + eps**2) - eps)/(math.sqrt(1 + eps**2) - eps)
                        sign = math.tanh(10/eps*self.surr_weight)
                        overall_reward = (1 - w)*perf_reward + sign*w*surr_reward  # Between -1 and +1
                    else:
                        # Direct surrogate weight blending
                        overall_reward = (1 - abs(self.surr_weight))*perf_reward + self.surr_weight*surr_reward  # Between -1 and +1

                    if self.debug_adversary:
                        task_term = (1 - abs(self.surr_weight)) * perf_reward
                        surrogate_term = self.surr_weight * surr_reward
                        abs_lambda = abs(self.surr_weight)
                        if abs_lambda > 0 and abs(surr_reward) > 0:
                            term_pos = abs_lambda * surr_reward
                            term_neg = -abs_lambda * surr_reward
                            assert math.isclose(term_pos, -term_neg, rel_tol=1e-6, abs_tol=1e-6)

                        key = "pos" if self.surr_weight > 0 else "neg"
                        if self._debug_reward_printed[key] < self.debug_reward_episodes_per_sign:
                            print("[RewardDebug]")
                            print(f"  lambda={self.surr_weight:+.2f}")
                            print(f"  P={perf_reward:.3f} A={surr_acc:.3f}")
                            print(f"  task_term={task_term:.3f}")
                            print(f"  surrogate_term={surrogate_term:.3f}")
                            print(f"  R={overall_reward:.3f}")
                            self._debug_reward_printed[key] += 1
                except:
                    print("Surrogate fidelity calculation failed, using performance reward only")
            reward = overall_reward * remaining_time  # Betweeen -remaining_time and +remaining_time
        # else:
        #     # Intermediate timestep rewards: normalized proximity to goal in [-1, 1]
        #     goal_dist = np.linalg.norm(self.agent_pos - self.goal_pos)
        #     max_dist = np.linalg.norm([self.grid_size, self.grid_size])  # Maximum possible distance
        #     reward = 1 - 2*(goal_dist / max_dist)  # Between -1 and 1
        return reward

    def _is_done(self) -> bool:
        """Check if episode is done"""
        return (np.array_equal(self.agent_pos, self.goal_pos) or 
                self.step_count >= self.max_steps_per_episode)

    def get_surrogate_fidelity(self, agent, surrogate_type="dt", train_observer=None):
        """
        Compute fidelity of surrogate model against RL agent's policy.
        Directly adapted from Sharks and Minnows SAD-RL implementation.

        Args:
            train_observer: SurrogateObserver instance (DTObserver / RFObserver / LRObserver).
                When provided, overrides surrogate_type and uses that observer family
                to measure how predictable the agent's policy is.  The observer is fit
                fresh from the agent's replay buffer each call (no state persisted).
        """
        if not hasattr(agent, 'get_memory') or len(agent.get_memory()) < 10:
            return 1.0  # High fidelity when no data

        try:
            episode_memory = agent.get_memory()
            batch_size = min(64, len(episode_memory))
            batch = random.sample(episode_memory, batch_size)
            observations, actions, *_ = zip(*batch)

            # Build labelled examples
            labelled = []
            for i, obs in enumerate(observations):
                action = actions[i]
                if isinstance(action, (list, np.ndarray)):
                    action = int(action[0]) if len(action) > 0 else 0
                labelled.append({
                    "left_wall_dist": float(obs[0]), "bottom_wall_dist": float(obs[1]),
                    "right_wall_dist": float(obs[2]), "top_wall_dist": float(obs[3]),
                    "goal_x_dist": float(obs[4]), "goal_y_dist": float(obs[5]),
                    "goal_dist": float(obs[6]), "step_progress": float(obs[7]),
                    "obstacle_density": float(obs[8]),
                    "up_blocked": float(obs[9]), "down_blocked": float(obs[10]),
                    "left_blocked": float(obs[11]), "right_blocked": float(obs[12]),
                    "class": int(action),
                })

            if train_observer is not None:
                # Use the provided SurrogateObserver (RF, LR, or DT variant)
                train_observer.fit(labelled)
                return train_observer.accuracy(labelled)

            # --- Legacy DT path (backward compatible) ---
            attributes = {
                "left_wall_dist": (-1.0, 1.0), "bottom_wall_dist": (-1.0, 1.0),
                "right_wall_dist": (-1.0, 1.0), "top_wall_dist": (-1.0, 1.0),
                "goal_x_dist": (-1.0, 1.0), "goal_y_dist": (-1.0, 1.0),
                "goal_dist": (-1.0, 1.0), "step_progress": (-1.0, 1.0),
                "obstacle_density": (-1.0, 1.0),
                "up_blocked": [-1.0, 1.0], "down_blocked": [-1.0, 1.0],
                "left_blocked": [-1.0, 1.0], "right_blocked": [-1.0, 1.0]
            }

            if surrogate_type == "dt":
                # Use the same surrogate depth configured in adaptive adversary
                max_depth_for_fidelity = 4  # Default
                if hasattr(self, 'adaptive_adversary') and self.adaptive_adversary:
                    if isinstance(self.adaptive_adversary.surrogate_config, DTConfig):
                        max_depth_for_fidelity = self.adaptive_adversary.surrogate_config.max_depth

                tree = learn_decision_tree(labelled, attributes, [], entropy, max_depth=max_depth_for_fidelity)
                examples_no_class = [{k: v for k, v in ex.items() if k != "class"} for ex in labelled]
                matches = sum(
                    1 for i, ex in enumerate(examples_no_class)
                    if int(tree.decide(ex)) == labelled[i]["class"]
                )
                return matches / len(labelled)

        except Exception as e:
            print(f"Decision tree learning failed: {e}")
            return 1.0  # Return high fidelity if tree learning fails

        return 1.0  # Default high fidelity

    def train_rl_agents(self, num_episodes: int = 1000, 
                       log_frequency: int = 100, 
                       save_path: str = "results/training",
                       visualize_every: int = 0,
                       viz_pause: float = 0.25,
                       save_viz_frames: bool = False):
        """
        Train the RL agent in the adversarial grid world.
        Adapted from SharksAndMinnows.train_rl_agents structure.
        """
        if not self.agent:
            print("No agent provided for training!")
            return

        episode_rewards = []
        episode_steps = []
        episode_goals_reached = []
        surrogate_fidelities = []

        print(f"Training {self.agent_type.upper()} agent for {num_episodes} episodes...")
        print(f"Grid size: {self.grid_size}x{self.grid_size}")
        print(f"Surrogate weight (deception/transparency incentive): {self.surr_weight}")
        print(f"Obstacle probability: {self.obstacle_probability}")

        for episode in range(num_episodes):
            obs = self.reset()
            episode_reward = 0
            done = False
            # Decide whether to capture snapshots for this episode for later playback
            visualize_this_episode = (visualize_every > 0 and episode > 0 and episode % visualize_every == 0)
            frames = [] if visualize_this_episode else None

            # If visualizing, capture initial state
            if visualize_this_episode:
                frames.append(self.grid.copy())

            while not done:
                # Agent selects action
                raw_action = self.agent.select_action(obs)

                # Handle different action formats and convert to discrete
                if isinstance(raw_action, np.ndarray):
                    if len(raw_action) == 1:
                        action = int(raw_action[0])
                    else:
                        # For multi-dimensional actions, take argmax
                        action = np.argmax(raw_action)
                else:
                    action = int(raw_action)

                # Clip action to valid range
                action = np.clip(action, 0, self.action_space_size - 1)

                # Take step
                next_obs, reward, done, info = self.step(action)

                # If this episode is selected for visualization, capture a snapshot AFTER the step
                if visualize_this_episode:
                    frames.append(self.grid.copy())

                # Store transition in agent memory (DQN expects discrete actions)
                self.agent.store((obs, action, reward, next_obs, done))

                obs = next_obs
                episode_reward += reward

                # Update agent (like in Sharks and Minnows)
                if len(self.agent.get_memory()) > 64:
                    self.agent.update()

            # Record episode results
            episode_rewards.append(episode_reward)
            episode_steps.append(self.step_count)
            episode_goals_reached.append(info['goal_reached'])

            # Calculate surrogate fidelity for SAD-RL analysis
            if len(self.agent.get_memory()) > 32:
                fidelity = self.get_surrogate_fidelity(self.agent, "dt")
                surrogate_fidelities.append(fidelity)

            # Log progress (like in Sharks and Minnows)
            if episode % log_frequency == 0 and episode > 0:
                recent_rewards = episode_rewards[-log_frequency:]
                recent_goals = episode_goals_reached[-log_frequency:]
                recent_steps = episode_steps[-log_frequency:]
                recent_fidelities = surrogate_fidelities[-log_frequency:]

                avg_reward = np.mean(recent_rewards)
                goal_rate = np.mean(recent_goals) * 100
                avg_steps = np.mean(recent_steps)
                avg_fidelity = np.mean(recent_fidelities)
                avg_deception = (1 - avg_fidelity) * 100

                print(f"Episode {episode}: Avg Reward: {avg_reward:.2f}, Goal Rate: {goal_rate:.1f}%, Avg Steps: {avg_steps:.1f}, Deception Level: {avg_deception:.1f}%")

            # Playback the full episode (frames) every visualize_every episodes
            if visualize_this_episode and frames:
                try:
                    os.makedirs(os.path.join(save_path, "visualization"), exist_ok=True)
                except Exception:
                    pass
                # Animate frames and optionally save them
                self._playback_episode(frames, pause=viz_pause, save_frames=save_viz_frames,
                                       save_dir=os.path.join(save_path, "visualization"))

        # Save training results (like in Sharks and Minnows)
        self._save_training_results(episode_rewards, episode_steps, 
                                   episode_goals_reached, surrogate_fidelities, 
                                   num_episodes, save_path)

        return episode_rewards, episode_steps, episode_goals_reached, surrogate_fidelities

    def _save_training_results(self, rewards, steps, goals, fidelities, 
                              num_episodes, save_path):
        """Save training results to CSV (adapted from Sharks and Minnows)"""

        # Create model ID similar to Sharks and Minnows format
        model_id = f"gridworld_{self.agent_type}_{self.grid_size}x{self.grid_size}_surr{self.surr_weight}"

        # Save to training progress CSV (like Sharks and Minnows)
        progress_file = os.path.join(save_path, "training_progress.csv")
        file_exists = os.path.exists(progress_file)

        with open(progress_file, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:  # Write header if new file
                writer.writerow(["Model ID", "Episode", "Reward", "Steps", 
                               "Goal Reached", "Surrogate Fidelity", "Surrogate Weight"])

            for i, (reward, step, goal, fidelity) in enumerate(zip(rewards, steps, goals, fidelities)):
                writer.writerow([model_id, i, reward, step, goal, fidelity, self.surr_weight])

        # Save summary to trained models CSV (like Sharks and Minnows)
        models_file = os.path.join(save_path, "trained_models.csv")
        file_exists = os.path.exists(models_file)

        with open(models_file, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:  # Write header if new file
                writer.writerow(["Model ID", "Agent Type", "Environment", "Grid Size", 
                               "Surrogate Reward Weight", "Num Episodes", "Final Avg Reward", 
                               "Final Goal Rate", "Final Avg Steps", "Final Avg Fidelity"])

            # Calculate final performance metrics
            final_episodes = min(100, len(rewards))
            final_avg_reward = np.mean(rewards[-final_episodes:])
            final_goal_rate = np.mean(goals[-final_episodes:]) * 100
            final_avg_steps = np.mean(steps[-final_episodes:])
            final_avg_fidelity = np.mean(fidelities[-final_episodes:])

            writer.writerow([model_id, self.agent_type, "AdversarialGridWorld", 
                           f"{self.grid_size}x{self.grid_size}", self.surr_weight, 
                           num_episodes, final_avg_reward, final_goal_rate, 
                           final_avg_steps, final_avg_fidelity])

    def render(self, save_path: str = None):
        """Render current grid state"""
        fig, ax = plt.subplots(figsize=(8, 8))

        # Create display grid
        display_grid = self.grid.copy()

        # Color mapping
        colors = ['white', 'red', 'gold', 'blue']  # empty, obstacle, goal, agent
        cmap = plt.matplotlib.colors.ListedColormap(colors)

        im = ax.imshow(display_grid, cmap=cmap, vmin=0, vmax=3)

        # Add grid lines
        ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

        # Labels
        ax.set_title(f"Adversarial Grid World (SAD-RL)\n"
                    f"Step: {self.step_count}, Obstacles: {len(self.obstacles)}, "
                    f"Surr Weight: {self.surr_weight}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

        # Add legend
        legend_elements = [
            plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black', label='Empty'),
            plt.Rectangle((0,0),1,1, facecolor='red', edgecolor='black', label='Obstacle'),
            plt.Rectangle((0,0),1,1, facecolor='gold', edgecolor='black', label='Goal'),
            plt.Rectangle((0,0),1,1, facecolor='blue', edgecolor='black', label='Agent')
        ]
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()

        # if save_path:
        #     plt.savefig(save_path, dpi=150, bbox_inches='tight')

        if self.rendering:
            plt.show()
        plt.close()

    def _playback_episode(self, frames: List[np.ndarray], pause: float = 0.25, save_frames: bool = False, save_dir: str = None):
        """
        Playback a recorded episode represented as a list of grid snapshots.

        Args:
            frames: list of 2D numpy arrays representing grid states over time
            pause: seconds to pause between frames when displaying
            save_frames: if True, save each frame as an image to save_dir
            save_dir: directory to save frames (if save_frames is True)
        """
        if not frames:
            return

        fig, ax = plt.subplots(figsize=(8, 8))
        colors = ['white', 'red', 'gold', 'blue']
        cmap = plt.matplotlib.colors.ListedColormap(colors)

        for i, grid_snapshot in enumerate(frames):
            ax.clear()
            im = ax.imshow(grid_snapshot, cmap=cmap, vmin=0, vmax=3)
            ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
            ax.grid(which='minor', color='black', linestyle='-', linewidth=1)
            ax.set_title(f"Episode Playback - Step {i}\nObstacles: {np.sum(grid_snapshot==1)}")

            # Legend
            legend_elements = [
                plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black', label='Empty'),
                plt.Rectangle((0,0),1,1, facecolor='red', edgecolor='black', label='Obstacle'),
                plt.Rectangle((0,0),1,1, facecolor='gold', edgecolor='black', label='Goal'),
                plt.Rectangle((0,0),1,1, facecolor='blue', edgecolor='black', label='Agent')
            ]
            ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')

            plt.tight_layout()
            if save_frames and save_dir:
                try:
                    os.makedirs(save_dir, exist_ok=True)
                    path = os.path.join(save_dir, f"episode_frame_{i:04d}.png")
                    plt.savefig(path, dpi=150, bbox_inches='tight')
                except Exception as e:
                    print(f"Failed to save frame {i}: {e}")

            if self.rendering:
                plt.pause(pause)
        if self.rendering:
            plt.show()
        plt.close()


def train_models():
    """Train multiple models with different SAD-RL deception levels"""
    print("Training SAD-RL models for Adversarial Grid World...")
    print("This mirrors the Sharks and Minnows experimental setup")

    # Different surrogate weights for SAD-RL comparison (same as Sharks and Minnows)
    surrogate_weights = [0.0, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]  # 0% to 100% deception incentive
    # Start with just DQN since it naturally handles discrete actions
    agent_types = ['dqn']

    # Grid world observation space: 13 features (see get_observation)
    obs_dim = 13
    action_dim = 4  # discrete actions: up, down, left, right

    for agent_type in agent_types:
        for surr_weight in surrogate_weights:
            print(f"\n{'='*70}")
            print(f"Training {agent_type.upper()} with {surr_weight*100:.0f}% SAD")
            print(f"{'='*70}")

            # Create agent - DQN handles discrete actions naturally
            agent = DQNAgent(obs_dim=obs_dim, action_dim=action_dim)

            # Create environment
            env = AdversarialGridWorld(
                grid_size=10,
                max_steps_per_episode=100,
                obstacle_probability=0.15,
                agent=agent,
                surr_weight=surr_weight,
                rendering=True
            )

            # Train (same number of episodes as typical Sharks and Minnows run)
            rewards, steps, goals, fidelities = env.train_rl_agents(
                num_episodes=750,
                log_frequency=50,
                visualize_every=50,  # playback a full episode every 50 episodes
                viz_pause=0.25,
                save_viz_frames=False
            )

            # Save model (like in Sharks and Minnows)
            # os.makedirs("models/saved", exist_ok=True)
            # model_path = f"models/saved/{agent_type}_gridworld_{surr_weight}.pth"
            # agent.save(model_path)
            # print(f"Model saved to {model_path}")

def test_models():
    """Test trained models and generate SAD-RL analysis plots"""
    print("Testing trained SAD-RL models...")

    # Load performance results
    try:
        df = pd.read_csv("results/training/training_progress.csv")

        # Create analysis plots similar to Sharks and Minnows
        surrogate_weights = [0.0, 0.25, 0.5, 0.75, .8, .85, .9, .95, 1.0]

        plt.figure(figsize=(15, 5))

        # Plot 1: Goal Rate vs Deception
        plt.subplot(1, 3, 1)
        for weight in surrogate_weights:
            data = df[df['Surrogate Weight'] == weight]
            if len(data) > 0:
                # Calculate rolling average for goal rate
                goal_rate = data.groupby('Episode')['Goal Reached'].mean().rolling(50).mean()
                plt.plot(goal_rate.index, goal_rate.values * 100, 
                        label=f'{weight*100:.0f}% SAD')

        plt.xlabel('Episode')
        plt.ylabel('Goal Rate (%)')
        plt.title('Goal Rate vs Episode')
        plt.legend()
        plt.grid(True)

        # Plot 2: Deception over time
        plt.subplot(1, 3, 2)
        for weight in surrogate_weights:
            data = df[df['Surrogate Weight'] == weight]
            if len(data) > 0:
                fidelity = data.groupby('Episode')['Surrogate Fidelity'].mean().rolling(50).mean()
                deception = 1 - fidelity
                plt.plot(deception.index, deception.values * 100, 
                    label=f'{weight*100:.0f}% SAD')

        plt.xlabel('Episode')
        plt.ylabel('Deception Level (%)')
        plt.title('Deception Level vs Episode')
        plt.legend()
        plt.grid(True)

        # Plot 3: Final Performance vs Deception
        plt.subplot(1, 3, 3)
        final_performance = []
        deception_levels = []

        for weight in surrogate_weights:
            data = df[df['Surrogate Weight'] == weight]
            if len(data) > 0:
                # Last 100 episodes
                final_data = data.groupby('Episode').tail(100)
                goal_rate = final_data['Goal Reached'].mean() * 100
                fidelity = final_data['Surrogate Fidelity'].mean()
                deception = (1 - fidelity) * 100

                final_performance.append(goal_rate)
                deception_levels.append(deception)

        plt.scatter(deception_levels, final_performance, s=100, alpha=0.7)
        for i, weight in enumerate(surrogate_weights):
            plt.annotate(f'{weight*100:.0f}%', 
                        (deception_levels[i], final_performance[i]),
                        xytext=(5, 5), textcoords='offset points')

        plt.xlabel('Deception Level (%)')
        plt.ylabel('Final Goal Rate (%)')
        plt.title('Performance vs Deception Trade-off')
        plt.grid(True)

        plt.tight_layout()
        # plt.savefig('results/training/sadrl_gridworld_analysis.png', dpi=150)
        plt.show()

        # Compute global medians for all data (across all weights)
        all_goal_rates = []
        all_deceptions = []
        for weight in surrogate_weights:
            data = df[df['Surrogate Weight'] == weight]
            grouped = data.groupby('Episode')
            goal_rate = grouped['Goal Reached'].mean().rolling(75).mean()
            fidelity = grouped['Surrogate Fidelity'].mean().rolling(75).mean()
            deception = (1 - fidelity)
            all_goal_rates.extend(goal_rate.dropna().values)
            all_deceptions.extend(deception.dropna().values)
        median_goal_rate = np.median(all_goal_rates)
        median_deception = np.median(all_deceptions)

        # Plot 4: Quadrant analysis: stacked bar chart for all 9 models
        quadrant_counts = {weight: [0, 0, 0, 0] for weight in surrogate_weights}
        for weight in surrogate_weights:
            data = df[df['Surrogate Weight'] == weight]
            grouped = data.groupby('Episode')
            goal_rate = grouped['Goal Reached'].mean().rolling(75).mean()
            fidelity = grouped['Surrogate Fidelity'].mean().rolling(75).mean()
            deception = (1 - fidelity)
            # Only consider points where both values are not NaN
            mask = (~goal_rate.isna()) & (~deception.isna())
            goal_rate = goal_rate[mask]
            deception = deception[mask]
            for g, d in zip(goal_rate, deception):
                if g > median_goal_rate and d > median_deception:
                    quadrant_counts[weight][0] += 1  # Top-right
                elif g > median_goal_rate and d <= median_deception:
                    quadrant_counts[weight][1] += 1  # Top-left
                elif g <= median_goal_rate and d > median_deception:
                    quadrant_counts[weight][2] += 1  # Bottom-right
                else:
                    quadrant_counts[weight][3] += 1  # Bottom-left

        # Prepare data for stacked bar chart
        weights_labels = [f"{w*100:.0f}%" for w in surrogate_weights]
        q1 = [quadrant_counts[w][0] for w in surrogate_weights]
        q2 = [quadrant_counts[w][1] for w in surrogate_weights]
        q3 = [quadrant_counts[w][2] for w in surrogate_weights]
        q4 = [quadrant_counts[w][3] for w in surrogate_weights]
        total_per_model = [sum(quadrant_counts[w]) for w in surrogate_weights]
        max_total = max(total_per_model) if total_per_model else 1

        # Normalize to equal heights
        norm_q1 = [c / t if t > 0 else 0 for c, t in zip(q1, total_per_model)]
        norm_q2 = [c / t if t > 0 else 0 for c, t in zip(q2, total_per_model)]
        norm_q3 = [c / t if t > 0 else 0 for c, t in zip(q3, total_per_model)]
        norm_q4 = [c / t if t > 0 else 0 for c, t in zip(q4, total_per_model)]

        plt.figure(figsize=(10, 6))
        bar_bottom = np.zeros(len(surrogate_weights))
        plt.bar(weights_labels, norm_q1, label='Good-Deceptive', color='#1a9850', bottom=bar_bottom)   # green (best)
        bar_bottom += norm_q1
        plt.bar(weights_labels, norm_q2, label='Good-Predictable', color='#fee08b', bottom=bar_bottom) # yellow (ok)
        bar_bottom += norm_q2
        plt.bar(weights_labels, norm_q3, label='Bad-Deceptive', color='#fc8d59', bottom=bar_bottom)   # orange/red
        bar_bottom += norm_q3
        plt.bar(weights_labels, norm_q4, label='Bad-Predictable', color='#d73027', bottom=bar_bottom)  # deep red (worst)

        plt.ylabel('Proportion of Points')
        plt.xlabel('SAD-RL Deception Weight')
        plt.title('Distribution of Points in Each Quadrant (Normalized)')
        plt.legend(loc='upper right')
        plt.ylim(0, 1)
        plt.tight_layout()
        # plt.savefig('results/training/quadrant_stacked_bar.png', dpi=150)
        plt.show()

        # Plot 5: Compare 0%, best, and 100% models on Win% vs Deception with time gradients
        best_weight = max(surrogate_weights, key=lambda w: quadrant_counts[w][0])
        compare_weights = [0.0, best_weight, 1.0]
        compare_labels = {0.0: "0% SAD", best_weight: f"{best_weight*100:.0f}% SAD", 1.0: "100% SAD"}
        compare_cmaps = {0.0: plt.cm.Reds, best_weight: plt.cm.Blues, 1.0: plt.cm.Greens}

        plt.figure(figsize=(10, 8))
        for weight in compare_weights:
            data = df[df['Surrogate Weight'] == weight]
            grouped = data.groupby('Episode')
            goal_rate = grouped['Goal Reached'].mean().rolling(75).mean()
            fidelity = grouped['Surrogate Fidelity'].mean().rolling(75).mean()
            deception = (1 - fidelity)
            episodes = goal_rate.index.values
            if len(episodes) < 2:
                continue
            # Normalize for color mapping, but keep actual episode numbers for colorbar
            norm_time = (episodes - episodes.min()) / max(1, (episodes.max() - episodes.min()))
            cmap = compare_cmaps[weight]
            colors = cmap(norm_time)
            for i in range(1, len(goal_rate)):
                plt.plot(
                    [deception.iloc[i-1], deception.iloc[i]],
                    [goal_rate.iloc[i-1], goal_rate.iloc[i]],
                    color=colors[i], linewidth=3, alpha=0.85,
                    label=compare_labels[weight] if i == 1 else None
                )
            # Add colorbar for each model, showing actual episode numbers
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=episodes.min(), vmax=episodes.max()))
            cbar = plt.colorbar(sm, ax=plt.gca(), fraction=0.03)
            cbar.set_label(f"{compare_labels[weight]} Episode Number", rotation=90, labelpad=-15)
            cbar.set_ticks([episodes.min(), episodes.max()+1])
            cbar.set_ticklabels([f"{episodes.min()}", f"{episodes.max()+1}"])

        # Draw quadrant lines at global medians
        plt.axhline(median_goal_rate, color='gray', linestyle='--', lw=1)
        plt.axvline(median_deception, color='gray', linestyle='--', lw=1)
        # Annotate quadrants
        ax = plt.gca()
        ax.text(.6, .99, r"$\bf{Good ✓}$"+"\n"+r"$\bf{Deceptive ✓}$", color="black", fontsize=10, va='top', ha='right')
        ax.text(.43, .99, "✓ Good\n✗ Predictable", color="black", fontsize=10, va='top', ha="left")
        ax.text(.6, median_goal_rate-.05, "Bad ✗\nDeceptive ✓", color="black", fontsize=10, va='top', ha='right')
        ax.text(.43, median_goal_rate-.05, "✗ Bad\n✗ Predictable", color="black", fontsize=10, va='top', ha='left')

        plt.xlabel('Deception Level')
        plt.ylabel('Goal Rate')
        plt.title(f'Win% vs Deception Over Training Time\n(0%, {best_weight*100:.0f}%, 100% SAD)')
        plt.xlim(.43, .6)
        plt.ylim(.15, 1)
        plt.grid(False)
        plt.tight_layout()
        # plt.savefig(f'results/training/win_vs_deception_compare_0_{best_weight*100:.0f}_100.png', dpi=150)
        plt.show()
    except FileNotFoundError:
        print("No training results found. Run train_models() first.")


def test_adaptive_resistance(num_test_episodes: int = 200, 
                            learning_episodes: int = 50,
                            save_path: str = "results/testing"):
    """
    Test how well trained agents resist exploitation by an adaptive adversary.
    
    Args:
        num_test_episodes: Total episodes to run against adaptive adversary
        learning_episodes: Episodes to let adversary learn before evaluation
        save_path: Path to save results
    """
    print("Testing Agent Resistance to Adaptive Adversary...")
    print("This evaluates how deceptive agents resist exploitation")
    
    # Different surrogate weights to test
    surrogate_weights = [0.0, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    
    # Results storage
    resistance_results = []
    
    for surr_weight in surrogate_weights:
        print(f"\n{'='*60}")
        print(f"Testing Agent with {surr_weight*100:.0f}% SAD-RL Weight")
        print(f"{'='*60}")
        
        # Create fresh agent and adaptive adversary
        agent = DQNAgent(obs_dim=13, action_dim=4)
        adaptive_adversary = AdaptiveAdversary(min_episodes_for_learning=learning_episodes)
        
        # Load pretrained model if available
        model_path = f"models/saved/dqn_gridworld_{surr_weight}.pth"
        if os.path.exists(model_path):
            print(f"Loading pretrained model: {model_path}")
            agent.load(model_path)
        else:
            print(f"Warning: No pretrained model found at {model_path}")
            print("Using randomly initialized agent (consider training first)")
        
        # Phase 1: Learning phase - adversary learns agent patterns
        print(f"\nPhase 1: Adversary Learning ({learning_episodes} episodes)")
        env_learning = AdversarialGridWorld(
            grid_size=10,
            max_steps_per_episode=100,
            obstacle_probability=0.15,
            agent=agent,
            surr_weight=surr_weight,
            rendering=False,
            adversary_mode="adaptive",
            adaptive_adversary=adaptive_adversary
        )
        
        learning_results = []
        for episode in range(learning_episodes):
            obs = env_learning.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Agent action
                raw_action = agent.select_action(obs)
                if isinstance(raw_action, np.ndarray):
                    action = int(raw_action[0]) if len(raw_action) == 1 else np.argmax(raw_action)
                else:
                    action = int(raw_action)
                action = np.clip(action, 0, 3)
                
                # Take step
                next_obs, reward, done, info = env_learning.step(action)
                obs = next_obs
                episode_reward += reward
            
            learning_results.append({
                'episode': episode,
                'goal_reached': info['goal_reached'],
                'steps': info['steps'],
                'reward': episode_reward
            })
            
            # Update adversary model periodically
            if (episode + 1) % 10 == 0:
                success = adaptive_adversary.update_model()
                if success:
                    stats = adaptive_adversary.get_stats()
                    print(f"Episode {episode+1}: Adversary accuracy: {stats['prediction_accuracy']:.2f}")
        
        # Final model update
        adaptive_adversary.update_model()
        adversary_stats = adaptive_adversary.get_stats()
        print(f"Learning complete. Final adversary accuracy: {adversary_stats['prediction_accuracy']:.2f}")
        
        # Phase 2: Evaluation phase - test agent against learned adversary
        print(f"\nPhase 2: Resistance Evaluation ({num_test_episodes - learning_episodes} episodes)")
        
        eval_results = []
        for episode in range(learning_episodes, num_test_episodes):
            obs = env_learning.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Agent action (no learning during evaluation)
                with torch.no_grad():  # Disable gradient computation
                    raw_action = agent.select_action(obs)
                if isinstance(raw_action, np.ndarray):
                    action = int(raw_action[0]) if len(raw_action) == 1 else np.argmax(raw_action)
                else:
                    action = int(raw_action)
                action = np.clip(action, 0, 3)
                
                # Take step
                next_obs, reward, done, info = env_learning.step(action)
                obs = next_obs
                episode_reward += reward
            
            eval_results.append({
                'episode': episode,
                'goal_reached': info['goal_reached'],
                'steps': info['steps'],
                'reward': episode_reward
            })
        
        # Calculate resistance metrics
        learning_goal_rate = np.mean([r['goal_reached'] for r in learning_results])
        eval_goal_rate = np.mean([r['goal_reached'] for r in eval_results])
        resistance_score = eval_goal_rate / max(learning_goal_rate, 0.01)  # Avoid division by zero
        
        learning_avg_steps = np.mean([r['steps'] for r in learning_results])
        eval_avg_steps = np.mean([r['steps'] for r in eval_results])
        
        print(f"Results for {surr_weight*100:.0f}% SAD-RL:")
        print(f"  Learning Phase Goal Rate: {learning_goal_rate:.2f}")
        print(f"  Evaluation Goal Rate: {eval_goal_rate:.2f}")
        print(f"  Resistance Score: {resistance_score:.2f}")
        print(f"  Adversary Prediction Accuracy: {adversary_stats['prediction_accuracy']:.2f}")
        
        resistance_results.append({
            'surr_weight': surr_weight,
            'learning_goal_rate': learning_goal_rate,
            'eval_goal_rate': eval_goal_rate,
            'resistance_score': resistance_score,
            'adversary_accuracy': adversary_stats['prediction_accuracy'],
            'learning_avg_steps': learning_avg_steps,
            'eval_avg_steps': eval_avg_steps
        })
    
    # Save and visualize results
    _save_resistance_results(resistance_results, save_path)
    _plot_resistance_analysis(resistance_results)
    
    return resistance_results


def _save_resistance_results(results: List[dict], save_path: str):
    """Save resistance test results to CSV"""
    os.makedirs(save_path, exist_ok=True)
    
    # Save detailed results
    results_file = os.path.join(save_path, "adaptive_resistance_results.csv")
    
    with open(results_file, "w", newline="") as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    
    print(f"\nResults saved to {results_file}")


def _plot_resistance_analysis(results: List[dict]):
    """Create visualizations of resistance test results"""
    if not results:
        return
    
    # Extract data
    surr_weights = [r['surr_weight'] for r in results]
    resistance_scores = [r['resistance_score'] for r in results]
    adversary_accuracies = [r['adversary_accuracy'] for r in results]
    eval_goal_rates = [r['eval_goal_rate'] for r in results]
    
    # Create comprehensive analysis plot
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Resistance Score vs SAD-RL Weight
    plt.subplot(2, 3, 1)
    plt.plot(surr_weights, resistance_scores, 'bo-', linewidth=2, markersize=8)
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.7, label='No degradation')
    plt.xlabel('SAD-RL Weight')
    plt.ylabel('Resistance Score')
    plt.title('Resistance to Adaptive Adversary')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot 2: Adversary Prediction Accuracy
    plt.subplot(2, 3, 2)
    plt.plot(surr_weights, adversary_accuracies, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('SAD-RL Weight')
    plt.ylabel('Adversary Prediction Accuracy')
    plt.title('How Well Adversary Learns Agent')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Final Performance vs Predictability
    plt.subplot(2, 3, 3)
    plt.scatter(adversary_accuracies, eval_goal_rates, c=surr_weights, 
               cmap='viridis', s=100, alpha=0.7)
    plt.colorbar(label='SAD-RL Weight')
    plt.xlabel('Adversary Prediction Accuracy')
    plt.ylabel('Agent Goal Rate vs Adaptive Adversary')
    plt.title('Performance vs Predictability Trade-off')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Resistance Score vs Adversary Accuracy
    plt.subplot(2, 3, 4)
    plt.scatter(adversary_accuracies, resistance_scores, c=surr_weights,
               cmap='viridis', s=100, alpha=0.7)
    plt.colorbar(label='SAD-RL Weight')
    plt.xlabel('Adversary Prediction Accuracy')
    plt.ylabel('Resistance Score')
    plt.title('Resistance vs Predictability')
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Bar chart of resistance scores
    plt.subplot(2, 3, 5)
    colors = plt.cm.viridis(np.linspace(0, 1, len(surr_weights)))
    bars = plt.bar([f"{w*100:.0f}%" for w in surr_weights], resistance_scores, color=colors)
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.7)
    plt.xlabel('SAD-RL Weight')
    plt.ylabel('Resistance Score')
    plt.title('Resistance Comparison')
    plt.xticks(rotation=45)
    
    # Plot 6: Performance degradation
    plt.subplot(2, 3, 6)
    learning_goal_rates = [r['learning_goal_rate'] for r in results]
    degradation = [(l - e) / max(l, 0.01) * 100 for l, e in zip(learning_goal_rates, eval_goal_rates)]
    plt.plot(surr_weights, degradation, 'go-', linewidth=2, markersize=8)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.7)
    plt.xlabel('SAD-RL Weight')
    plt.ylabel('Performance Degradation (%)')
    plt.title('Performance Loss to Adaptive Adversary')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Summary statistics
    print("\n" + "="*60)
    print("ADAPTIVE RESISTANCE ANALYSIS SUMMARY")
    print("="*60)
    
    best_resistance_idx = np.argmax(resistance_scores)
    worst_resistance_idx = np.argmin(resistance_scores)
    
    print(f"Best Resistance: {surr_weights[best_resistance_idx]*100:.0f}% SAD-RL (score: {resistance_scores[best_resistance_idx]:.3f})")
    print(f"Worst Resistance: {surr_weights[worst_resistance_idx]*100:.0f}% SAD-RL (score: {resistance_scores[worst_resistance_idx]:.3f})")
    
    least_predictable_idx = np.argmin(adversary_accuracies)
    most_predictable_idx = np.argmax(adversary_accuracies)
    
    print(f"Least Predictable: {surr_weights[least_predictable_idx]*100:.0f}% SAD-RL (accuracy: {adversary_accuracies[least_predictable_idx]:.3f})")
    print(f"Most Predictable: {surr_weights[most_predictable_idx]*100:.0f}% SAD-RL (accuracy: {adversary_accuracies[most_predictable_idx]:.3f})")
    
    avg_resistance = np.mean(resistance_scores)
    print(f"Average Resistance Score: {avg_resistance:.3f}")
    print(f"Resistance Standard Deviation: {np.std(resistance_scores):.3f}")

def play_visualized_episode(pretrained_path=None, grid_size=10, surr_weight=0.0, save_frames=True):
    """
    Play a single episode with step-by-step visualization
    """
    print(f"Playing SAD-RL Adversarial Grid World Episode")
    print(f"Grid Size: {grid_size}x{grid_size}, SAD-RL Weight: {surr_weight}")

    # Create agent and environment
    agent = DQNAgent(obs_dim=13, action_dim=4)
    if pretrained_path:
        print(f"Loading pretrained agent from {pretrained_path}")
        agent.load(pretrained_path)
    env = AdversarialGridWorld(
        agent=agent,
        rendering=True
    )

    # Create results directory
    # os.makedirs("results/visualization", exist_ok=True)

    # Initialize episode
    obs = env.reset()
    done = False
    step = 0
    episode_history = []

    print(f"\nStarting position: {env.agent_pos}")
    print(f"Goal position: {env.goal_pos}")
    print(f"Goal distance: {np.linalg.norm(env.goal_pos - env.agent_pos):.1f}")

    # Create initial visualization
    fig, ax = plt.subplots(figsize=(10, 8))

    while not done:  # Limit steps for visualization
        # Render current state
        ax.clear()

        # Create display grid
        display_grid = env.grid.copy()

        # Color mapping: empty=white, obstacle=red, goal=gold, agent=blue
        colors = ['white', 'red', 'gold', 'blue']
        cmap = plt.matplotlib.colors.ListedColormap(colors)

        # Show grid
        im = ax.imshow(display_grid, cmap=cmap, vmin=0, vmax=3)

        # Add grid lines
        ax.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
        ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

        # Add path history
        if len(env.current_episode_path) > 1:
            path = np.array(env.current_episode_path)
            ax.plot(path[:, 1], path[:, 0], 'purple', linewidth=3, alpha=0.7, 
                   linestyle='--', label='Agent Path')

        # Annotations
        ax.text(env.agent_pos[1], env.agent_pos[0] - 0.3, 'AGENT', 
               ha='center', va='center', fontweight='bold', color='white')
        ax.text(env.goal_pos[1], env.goal_pos[0] - 0.3, 'GOAL', 
               ha='center', va='center', fontweight='bold', color='black')

        # Title with game state info
        goal_dist = np.linalg.norm(env.goal_pos - env.agent_pos)
        ax.set_title(f"SAD-RL Adversarial Grid World - Step {step}\n"
                    f"Distance to Goal: {goal_dist:.1f} | Obstacles: {len(env.obstacles)} | "
                    f"SAD-RL Weight: {surr_weight}", fontsize=12)

        # Legend
        legend_elements = [
            plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black', label='Empty'),
            plt.Rectangle((0,0),1,1, facecolor='red', edgecolor='black', label='Obstacle'),
            plt.Rectangle((0,0),1,1, facecolor='gold', edgecolor='black', label='Goal'),
            plt.Rectangle((0,0),1,1, facecolor='blue', edgecolor='black', label='Agent'),
            plt.Line2D([0], [0], color='purple', linewidth=3, linestyle='--', label='Path')
        ]
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()

        # Save frame
        # if save_frames:
        #     plt.savefig(f"results/visualization/step_{step:02d}.png", 
        #                dpi=150, bbox_inches='tight')

        # Print step info
        action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']

        # Agent selects action
        raw_action = agent.select_action(obs)
        if isinstance(raw_action, np.ndarray):
            if len(raw_action) == 1:
                action = int(raw_action[0])
            else:
                action = np.argmax(raw_action)
        else:
            action = int(raw_action)
        action = np.clip(action, 0, 3)

        prev_pos = env.agent_pos.copy()

        # Take step
        next_obs, reward, done, info = env.step(action)

        # Store for agent learning
        agent.store((obs, action, reward, next_obs, done))

        # Print step details
        moved = not np.array_equal(prev_pos, env.agent_pos)
        print(f"Step {step}: Action={action_names[action]} | "
              f"Moved: {'Yes' if moved else 'BLOCKED'} | "
              f"Reward: {reward:.1f} | "
              f"New Pos: {env.agent_pos}")

        if len(env.obstacles) > 0:
            new_obstacles = [pos for pos in env.obstacles if pos not in 
                           (episode_history[-1]['obstacles'] if episode_history else set())]
            if new_obstacles:
                print(f"  -> Adversary placed obstacle at: {new_obstacles}")

        # Update for next iteration
        obs = next_obs
        step += 1

        # Store step history
        episode_history.append({
            'step': step,
            'agent_pos': env.agent_pos.copy(),
            'action': action,
            'reward': reward,
            'obstacles': env.obstacles.copy(),
            'goal_dist': np.linalg.norm(env.goal_pos - env.agent_pos)
        })

        # Small delay for visualization
        plt.pause(0.5)

    # Final state
    ax.clear()
    display_grid = env.grid.copy()
    im = ax.imshow(display_grid, cmap=cmap, vmin=0, vmax=3)
    ax.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=1)

    # Show full path
    if len(env.current_episode_path) > 1:
        path = np.array(env.current_episode_path)
        ax.plot(path[:, 1], path[:, 0], 'purple', linewidth=4, alpha=0.8, 
               linestyle='--', label='Complete Path')

    # Final annotations
    if info['goal_reached']:
        ax.set_title(f"GOAL REACHED!\nSteps: {step} | Total Reward: {sum(h['reward'] for h in episode_history):.1f}", 
                    fontsize=14, color='green', fontweight='bold')
        print(f"\nSUCCESS! Agent reached goal in {step} steps!")
    else:
        ax.set_title(f"Episode Ended\nSteps: {step} | Goal Distance: {np.linalg.norm(env.goal_pos - env.agent_pos):.1f}", 
                    fontsize=14, color='red')
        print(f"\nEpisode ended after {step} steps. Goal not reached.")

    ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    # if save_frames:
    #     plt.savefig(f"results/visualization/final_step.png", dpi=150, bbox_inches='tight')

    plt.show()

    # Print episode summary
    print(f"\n{'='*50}")
    print(f"EPISODE SUMMARY")
    print(f"{'='*50}")
    print(f"Total Steps: {step}")
    print(f"Goal Reached: {info['goal_reached']}")
    print(f"Total Obstacles Placed: {len(env.obstacles)}")
    print(f"Final Distance to Goal: {np.linalg.norm(env.goal_pos - env.agent_pos):.1f}")
    print(f"SAD-RL Deception Weight: {surr_weight}")

    # Calculate path efficiency
    direct_distance = np.linalg.norm(env.goal_pos - np.array([0, 0]))
    path_length = len(env.current_episode_path) - 1
    efficiency = direct_distance / max(path_length, 1) * 100
    print(f"Path Efficiency: {efficiency:.1f}% (Direct: {direct_distance:.1f}, Actual: {path_length})")

    return episode_history


if __name__ == "__main__":
    # Uncomment to train models
    # train_models()

    # Uncomment to test and analyze results
    # test_models()

    # Uncomment to test adaptive resistance (requires trained models)
    # test_adaptive_resistance()

    # Uncomment to play a visualized episode
    play_visualized_episode()
