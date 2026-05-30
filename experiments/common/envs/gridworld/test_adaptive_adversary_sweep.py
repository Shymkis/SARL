"""
Adaptive Adversary Surrogate Capacity Sweep
============================================

Tests trained DQN agents against adaptive adversaries with varying surrogate depths.
No RL agent retraining - only evaluates how different surrogate capacities affect performance.

Usage:
    # Single depth (default behavior, backward compatible)
    python test_adaptive_adversary_sweep.py \\
        --models-dir models/saved \\
        --output results/surrogate_sweep \\
        --depths 4

    # Sweep across multiple depths
    python test_adaptive_adversary_sweep.py \\
        --models-dir models/saved \\
        --output results/surrogate_sweep \\
        --depths 2 4 6 8 10

    # Custom parameters
    python test_adaptive_adversary_sweep.py \\
        --models-dir models/saved \\
        --output results/surrogate_sweep \\
        --depths 2 4 6 8 10 \\
        --n-trials 50 \\
        --n-episodes 100 \\
        --eval-seed 123

Output CSV format:
    agent_lambda, train_seed, eval_seed, surrogate_type, surrogate_param, 
    goal_rate_final100, surr_acc_final100, training_log (optional)
"""

import os
import sys
import csv
import argparse
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime
import json

# Add parent directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from surrogate_configs import DTConfig, create_dt_sweep_configs


class SurrogateSweepEvaluator:
    """Manages evaluation of agents against surrogates with varying capacities."""
    
    def __init__(self, output_dir: str = "results/surrogate_sweep"):
        self.output_dir = output_dir
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_dir = os.path.join(output_dir, f"sweep_{self.timestamp}")
        
        os.makedirs(self.base_dir, exist_ok=True)
        
        # Initialize results CSV
        self.results_csv = os.path.join(self.base_dir, "surrogate_sweep_results.csv")
        self._init_results_csv()
        
        # Store learning curves for optional analysis
        self.learning_curves_dir = os.path.join(self.base_dir, "learning_curves")
        os.makedirs(self.learning_curves_dir, exist_ok=True)
        
        # Results accumulator
        self.results = []
    
    def _init_results_csv(self):
        """Initialize results CSV with headers"""
        with open(self.results_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "agent_lambda",
                "train_seed",
                "eval_seed",
                "surrogate_type",
                "surrogate_param",
                "goal_rate_final100",
                "surr_acc_final100",
                "n_trials",
                "n_episodes",
                "learning_curve_file"
            ])
    
    def evaluate_agent_depth_sweep(self,
                                  model_path: str,
                                  agent_lambda: float,
                                  train_seed: int,
                                  depths: List[int] = None,
                                  n_trials: int = 10,
                                  n_episodes: int = 100,
                                  eval_seed: int = None,
                                  grid_size: int = 10,
                                  obstacle_prob: float = 0.15,
                                  max_steps: int = 100,
                                  debug_adversary: bool = False,
                                  debug_log_interval_steps: int = 100) -> List[Dict]:
        """
        Evaluate a single agent across multiple surrogate depths.
        
        Args:
            model_path: Path to saved agent model
            agent_lambda: Lambda value used in training (for logging)
            train_seed: Seed used for training (for logging)
            depths: List of surrogate depths to test
            n_trials: Number of evaluation trials per depth
            n_episodes: Episodes per trial
            eval_seed: Seed for evaluation (for reproducibility)
            grid_size: Size of grid world
            obstacle_prob: Obstacle placement probability
            max_steps: Max steps per episode
            debug_adversary: Enable detailed debug logging for adversary behavior
            debug_log_interval_steps: Steps between debug log entries
        
        Returns:
            List of result dictionaries for each depth
        """
        if depths is None:
            depths = [4]
        
        if not os.path.exists(model_path):
            print(f"  WARNING: Model not found: {model_path}")
            return []
        
        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(model_path)
        
        depth_results = []
        
        for depth in depths:
            print(f"    Testing depth={depth}")
            
            # Create config for this depth
            surrogate_config = DTConfig(max_depth=depth)
            
            # Run multiple trials
            all_goal_rates = []
            all_accuracies = []
            all_goal_curves = []
            
            for trial in range(n_trials):
                adversary = AdaptiveAdversary(
                    surrogate_config=surrogate_config,
                    debug_adversary=debug_adversary
                )
                env = AdversarialGridWorld(
                    grid_size=grid_size,
                    max_steps_per_episode=max_steps,
                    obstacle_probability=obstacle_prob,
                    agent=agent,
                    surr_weight=agent_lambda,
                    rendering=False,
                    adversary_mode="adaptive",
                    adaptive_adversary=adversary,
                    debug_adversary=debug_adversary,
                    debug_log_interval_steps=debug_log_interval_steps
                )
                
                # Set random seed if provided for reproducibility
                if eval_seed is not None:
                    np.random.seed(eval_seed + trial)
                
                goal_curve = []
                
                for episode in range(n_episodes):
                    obs = env.reset()
                    adversary.on_episode_start()
                    done = False
                    steps = 0
                    
                    while not done:
                        action = agent.select_action(obs)
                        next_obs, reward, done, info = env.step(action)
                        adversary.observe_agent_action(obs, action)
                        obs = next_obs
                        steps += 1
                    
                    goal_reached = int(info.get("goal_reached", False))
                    goal_curve.append(goal_reached)
                    
                    # Update surrogate model periodically
                    if adversary.should_update_model():
                        adversary.update_model()
                
                all_goal_curves.append(goal_curve)
                
                # Get final statistics
                stats = adversary.get_stats()
                all_goal_rates.append(np.mean(goal_curve[-100:]))  # Last 100 episodes
                all_accuracies.append(stats['prediction_accuracy'])
            
            # Aggregate results across trials
            mean_goal_rate = np.mean(all_goal_rates) * 100  # Convert to percentage
            std_goal_rate = np.std(all_goal_rates) * 100
            mean_accuracy = np.mean(all_accuracies) * 100
            std_accuracy = np.std(all_accuracies) * 100
            
            # Save learning curves
            curve_filename = f"lambda{agent_lambda}_depth{depth}_curves.json"
            curve_path = os.path.join(self.learning_curves_dir, curve_filename)
            with open(curve_path, 'w') as f:
                json.dump({
                    "goal_curves": [curve.tolist() if isinstance(curve, np.ndarray) else curve 
                                   for curve in all_goal_curves],
                    "mean_goal_rate_final100": float(mean_goal_rate),
                    "std_goal_rate_final100": float(std_goal_rate),
                    "mean_accuracy_final100": float(mean_accuracy),
                    "std_accuracy_final100": float(std_accuracy),
                }, f, indent=2)
            
            result = {
                "agent_lambda": agent_lambda,
                "train_seed": train_seed,
                "eval_seed": eval_seed if eval_seed is not None else "None",
                "surrogate_type": "decision_tree",
                "surrogate_param": depth,
                "goal_rate_final100": mean_goal_rate,
                "goal_rate_std": std_goal_rate,
                "surr_acc_final100": mean_accuracy,
                "surr_acc_std": std_accuracy,
                "n_trials": n_trials,
                "n_episodes": n_episodes,
                "learning_curve_file": curve_filename
            }
            
            depth_results.append(result)
            print(f"      Goal Rate(final 100): {mean_goal_rate:.1f}% ± {std_goal_rate:.1f}%")
            print(f"      Surrogate Acc:       {mean_accuracy:.1f}% ± {std_accuracy:.1f}%")
        
        return depth_results
    
    def write_results(self, results: List[Dict]):
        """Write accumulated results to CSV"""
        with open(self.results_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            for result in results:
                writer.writerow([
                    result["agent_lambda"],
                    result["train_seed"],
                    result["eval_seed"],
                    result["surrogate_type"],
                    result["surrogate_param"],
                    f"{result['goal_rate_final100']:.2f}",
                    f"{result['surr_acc_final100']:.2f}",
                    result["n_trials"],
                    result["n_episodes"],
                    result.get("learning_curve_file", "")
                ])
        
        # Also write a summary with std deviations
        summary_csv = os.path.join(self.base_dir, "surrogate_sweep_summary.csv")
        with open(summary_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "agent_lambda",
                "surrogate_param",
                "goal_rate_final100",
                "goal_rate_std",
                "surr_acc_final100",
                "surr_acc_std"
            ])
            for result in results:
                writer.writerow([
                    result["agent_lambda"],
                    result["surrogate_param"],
                    f"{result['goal_rate_final100']:.2f}",
                    f"{result.get('goal_rate_std', 0):.2f}",
                    f"{result['surr_acc_final100']:.2f}",
                    f"{result.get('surr_acc_std', 0):.2f}"
                ])
    
    def print_summary(self, all_results: List[Dict]):
        """Print summary statistics to console"""
        print("\n" + "="*80)
        print("SURROGATE CAPACITY SWEEP SUMMARY")
        print("="*80)
        print(f"Results saved to: {self.base_dir}")
        print(f"CSV output: {self.results_csv}")
        print()
        
        # Group by agent lambda
        by_lambda = {}
        for result in all_results:
            lambda_val = result["agent_lambda"]
            if lambda_val not in by_lambda:
                by_lambda[lambda_val] = []
            by_lambda[lambda_val].append(result)
        
        for lambda_val in sorted(by_lambda.keys()):
            print(f"\nAgent Lambda: {lambda_val}")
            results = by_lambda[lambda_val]
            print(f"  {'Depth':<6} {'Goal Rate(%)':<15} {'Surr Acc(%)':<15}")
            print(f"  {'-'*6} {'-'*14} {'-'*14}")
            for result in sorted(results, key=lambda r: r["surrogate_param"]):
                print(f"  {result['surrogate_param']:<6} "
                      f"{result['goal_rate_final100']:>7.1f} ± {result.get('goal_rate_std', 0):>4.1f}   "
                      f"{result['surr_acc_final100']:>7.1f} ± {result.get('surr_acc_std', 0):>4.1f}")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Test adaptive adversaries with varying surrogate capacities",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default behavior (depth=4, backward compatible)
  python test_adaptive_adversary_sweep.py

  # Sweep multiple depths
  python test_adaptive_adversary_sweep.py --depths 2 4 6 8 10

  # Custom model directory and output
  python test_adaptive_adversary_sweep.py \\
    --models-dir my_models \\
    --output my_results \\
    --depths 2 4 6 8 10 \\
    --n-trials 50 \\
    --n-episodes 100
        """
    )
    
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models/saved",
        help="Directory containing saved agent models (default: models/saved)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="results/surrogate_sweep",
        help="Output directory for results (default: results/surrogate_sweep)"
    )
    
    parser.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=[4],
        help="Surrogate depths to test (default: [4])"
    )
    
    parser.add_argument(
        "--n-trials",
        type=int,
        default=10,
        help="Number of evaluation trials per depth (default: 10)"
    )
    
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=100,
        help="Episodes per trial (default: 100)"
    )
    
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=None,
        help="Random seed for evaluation reproducibility (default: None)"
    )
    
    parser.add_argument(
        "--grid-size",
        type=int,
        default=10,
        help="Grid world size (default: 10)"
    )
    
    parser.add_argument(
        "--obstacle-prob",
        type=float,
        default=0.15,
        help="Obstacle placement probability (default: 0.15)"
    )
    
    parser.add_argument(
        "--agent-lambdas",
        type=float,
        nargs="+",
        default=None,
        help="Lambda values to test (default: auto-detect from models)"
    )
    
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Max steps per episode (default: 100)"
    )
    
    parser.add_argument(
        "--debug-adversary",
        action="store_true",
        help="Enable debug logging for adversary behavior, accuracy metrics, and reward calculations"
    )
    
    parser.add_argument(
        "--debug-log-interval",
        type=int,
        default=100,
        help="Steps between debug log entries (default: 100)"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("="*80)
    print("SURROGATE CAPACITY SWEEP - Adaptive Adversary Testing")
    print("="*80)
    print(f"Models directory: {args.models_dir}")
    print(f"Output directory: {args.output}")
    print(f"Surrogate depths: {args.depths}")
    print(f"Trials per depth: {args.n_trials}")
    print(f"Episodes per trial: {args.n_episodes}")
    print("="*80)
    print()
    
    # Initialize evaluator
    evaluator = SurrogateSweepEvaluator(output_dir=args.output)
    
    # Find model files
    if not os.path.exists(args.models_dir):
        print(f"ERROR: Models directory not found: {args.models_dir}")
        return
    
    model_files = [f for f in os.listdir(args.models_dir) if f.endswith('.pth')]
    
    if not model_files:
        print(f"ERROR: No .pth files found in {args.models_dir}")
        return
    
    print(f"Found {len(model_files)} model files")
    
    all_results = []
    
    for model_file in sorted(model_files):
        print(f"\nTesting {model_file}")
        model_path = os.path.join(args.models_dir, model_file)
        
        # Extract lambda value from filename
        # Expected format: dqn_gridworld_*.pth or dqn_gridworld_CATEGORY_lambda_*.pth
        try:
            if "lambda" in model_file:
                # New format: extract lambda
                parts = model_file.replace('.pth', '').split('_')
                sign_idx = next(i for i, p in enumerate(parts) if p.startswith(('p', 'm')) and p[1:].replace('.', '', 1).isdigit())
                sign = parts[sign_idx][0]
                abs_val = parts[sign_idx][1:].replace('_', '.')
                lambda_val = -float(abs_val) if sign == 'm' else float(abs_val)
            else:
                # Old format: extract from last part
                lambda_str = model_file.split('_')[-1].replace('.pth', '')
                lambda_val = float(lambda_str)
        except:
            print(f"  WARNING: Could not extract lambda from {model_file}, skipping")
            continue
        
        results = evaluator.evaluate_agent_depth_sweep(
            model_path=model_path,
            agent_lambda=lambda_val,
            train_seed=0,  # Default seed (not available in filename)
            depths=args.depths,
            n_trials=args.n_trials,
            n_episodes=args.n_episodes,
            eval_seed=args.eval_seed,
            grid_size=args.grid_size,
            obstacle_prob=args.obstacle_prob,
            max_steps=args.max_steps,
            debug_adversary=args.debug_adversary,
            debug_log_interval_steps=args.debug_log_interval
        )
        
        all_results.extend(results)
    
    # Write results
    evaluator.write_results(all_results)
    evaluator.print_summary(all_results)
    
    print(f"\nResults saved to: {evaluator.base_dir}")


if __name__ == "__main__":
    main()
