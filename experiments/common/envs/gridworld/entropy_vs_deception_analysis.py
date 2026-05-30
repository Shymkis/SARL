"""
Analyze correlation between action entropy and deception for SAD-RL models.
Tests whether deception is just randomness or structured behavior.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from collections import Counter
import pandas as pd

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld

# Create output directory
OUTPUT_DIR = "entropy_deception_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_DIR = "models/saved"
MODEL_FILES = [
    f"dqn_gridworld_{x}.pth" for x in ["0.0", "0.25", "0.5", "0.75", "0.8", "0.85", "0.9", "0.95", "1.0"]
]

N_EPISODES = 500  # Episodes per model to evaluate
EPSILON = 0.1  # Tolerance for continuous action prediction (not used for discrete)

def compute_action_entropy(actions):
    """
    Compute empirical action entropy for discrete actions.
    H = -sum(p(a) * log(p(a))) for each action type
    """
    if len(actions) == 0:
        return 0.0
        
    # Count occurrences of each action
    action_counts = Counter(actions)
    total_actions = len(actions)
    
    # Compute probabilities
    probabilities = [count / total_actions for count in action_counts.values()]
    
    # Compute entropy
    entropy = -sum(p * np.log2(p) for p in probabilities if p > 0)
    return entropy

def compute_episode_deception(observations, actions, max_depth=3):
    """
    Compute deception for one episode using surrogate model accuracy.
    D = 1 - A_e where A_e is surrogate accuracy on validation set.
    """
    if len(observations) < 20:  # Need minimum data for reliable train/val split
        return 0.0
    
    try:
        # Prepare data
        X = np.array(observations)
        y = np.array(actions)
        
        # Check if we have enough diversity in actions
        unique_actions = np.unique(y)
        if len(unique_actions) < 2:  # All actions are the same
            return 0.0  # Perfect predictability = no deception
        
        # Check if we have enough samples per class for stratified split
        action_counts = Counter(y)
        min_count = min(action_counts.values())
        
        if min_count < 2:  # Some actions appear only once
            # Use simple split without stratification
            test_size = max(4, int(0.2 * len(y)))  # At least 4 samples for test
            if test_size >= len(y):
                test_size = len(y) // 2  # Use half for test if dataset is very small
            
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=None
            )
        else:
            # Calculate appropriate test size ensuring we have enough samples
            test_size = max(len(unique_actions), int(0.2 * len(y)))  # At least one sample per class
            if test_size >= len(y):
                test_size = len(y) // 2
            
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
        
        # Ensure we still have valid splits
        if len(X_train) == 0 or len(X_val) == 0:
            return 0.0
        
        # Train decision tree surrogate
        dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        dt.fit(X_train, y_train)
        
        # Predict on validation set
        y_pred = dt.predict(X_val)
        
        # Compute accuracy
        accuracy = np.mean(y_pred == y_val)
        
        # Deception = 1 - accuracy
        deception = 1.0 - accuracy
        
        return deception
        
    except Exception as e:
        print(f"Error computing deception: {e}")
        return 0.0

def evaluate_model(model_path, model_name):
    """
    Evaluate one model across N_EPISODES episodes.
    Returns lists of (entropy, deception) pairs.
    """
    print(f"Evaluating {model_name}...")
    
    # Load model
    agent = DQNAgent(obs_dim=13, action_dim=4)
    agent.load(model_path)
    
    # Extract surrogate weight from model name
    surr_weight = float(model_name.split('_')[-1].replace('.pth', ''))
    
    entropies = []
    deceptions = []
    
    for episode in range(N_EPISODES):
        if episode % 20 == 0:
            print(f"  Episode {episode}/{N_EPISODES}")
        
        # Create environment (no adversary for this analysis)
        env = AdversarialGridWorld(
            grid_size=10,
            max_steps_per_episode=100,
            obstacle_probability=0.15,  # No obstacles for clean behavior analysis
            agent=agent,
            surr_weight=surr_weight,
            rendering=False,
            adversary_mode="heuristic"  # Minimal adversary
        )
        
        # Run one episode
        obs = env.reset()
        observations = []
        actions = []
        done = False
        
        while not done:
            # Store current observation
            observations.append(obs.copy())
            
            action = agent.select_action(obs)
            # Ensure action is scalar
            if isinstance(action, (list, np.ndarray)):
                action = int(action[0]) if len(action) > 0 else 0
            else:
                action = int(action)
            
            actions.append(action)
            obs, reward, done, info = env.step(action)
        
        # Now observations and actions have the same length
        # Compute entropy for this episode
        episode_entropy = compute_action_entropy(actions)
        
        # Compute deception for this episode
        episode_deception = compute_episode_deception(observations, actions)
        
        entropies.append(episode_entropy)
        deceptions.append(episode_deception)
    
    return entropies, deceptions

def main():
    """
    Main analysis function.
    """
    print("Starting Entropy vs Deception Analysis...")
    print("="*60)
    
    results = {}
    all_entropies = []
    all_deceptions = []
    all_surr_weights = []
    
    # Evaluate each model
    for model_file in MODEL_FILES:
        model_path = os.path.join(MODEL_DIR, model_file)
        
        if not os.path.exists(model_path):
            print(f"Model not found: {model_path}, skipping...")
            continue
        
        entropies, deceptions = evaluate_model(model_path, model_file)
        
        # Filter out extreme deception values (0 or 1) for more meaningful analysis
        filtered_entropies = []
        filtered_deceptions = []
        for entropy, deception in zip(entropies, deceptions):
            if 0 < deception < 1:  # Keep only intermediate deception values
                filtered_entropies.append(entropy)
                filtered_deceptions.append(deception)
        
        print(f"  Filtered {len(entropies) - len(filtered_entropies)} samples with extreme deception values")
        
        # Extract surrogate weight
        surr_weight = float(model_file.split('_')[-1].replace('.pth', ''))
        
        # Store results (use filtered data for analysis)
        results[model_file] = {
            'entropies': filtered_entropies,
            'deceptions': filtered_deceptions,
            'surr_weight': surr_weight,
            'mean_entropy': np.mean(filtered_entropies) if filtered_entropies else 0,
            'mean_deception': np.mean(filtered_deceptions) if filtered_deceptions else 0,
            'std_entropy': np.std(filtered_entropies) if filtered_entropies else 0,
            'std_deception': np.std(filtered_deceptions) if filtered_deceptions else 0
        }
        
        # Aggregate for overall correlation (use filtered data)
        all_entropies.extend(filtered_entropies)
        all_deceptions.extend(filtered_deceptions)
        all_surr_weights.extend([surr_weight] * len(filtered_entropies))
        
        # Compute per-model correlation
        if len(filtered_entropies) > 3:  # Need minimum points for correlation
            spearman_r, spearman_p = spearmanr(filtered_entropies, filtered_deceptions)
            pearson_r, pearson_p = pearsonr(filtered_entropies, filtered_deceptions)
            
            print(f"\n{model_file} (surr_weight={surr_weight}):")
            print(f"  Valid samples: {len(filtered_entropies)}/{len(entropies)}")
            print(f"  Mean Entropy: {np.mean(filtered_entropies):.3f} ± {np.std(filtered_entropies):.3f}")
            print(f"  Mean Deception: {np.mean(filtered_deceptions):.3f} ± {np.std(filtered_deceptions):.3f}")
            print(f"  Spearman ρ: {spearman_r:.3f} (p={spearman_p:.3f})")
            print(f"  Pearson r: {pearson_r:.3f} (p={pearson_p:.3f})")
            
            results[model_file]['spearman_r'] = spearman_r
            results[model_file]['spearman_p'] = spearman_p
            results[model_file]['pearson_r'] = pearson_r
            results[model_file]['pearson_p'] = pearson_p
        else:
            print(f"\n{model_file} (surr_weight={surr_weight}):")
            print(f"  Not enough valid samples for correlation: {len(filtered_entropies)}")
    
    # Overall correlation analysis
    print("\n" + "="*60)
    print("OVERALL ANALYSIS")
    print("="*60)
    print(f"Total valid samples: {len(all_entropies)}")
    
    if len(all_entropies) > 3:
        overall_spearman_r, overall_spearman_p = spearmanr(all_entropies, all_deceptions)
        overall_pearson_r, overall_pearson_p = pearsonr(all_entropies, all_deceptions)
        
        print(f"Overall Spearman ρ: {overall_spearman_r:.3f} (p={overall_spearman_p:.4f})")
        print(f"Overall Pearson r: {overall_pearson_r:.3f} (p={overall_pearson_p:.4f})")
        
        # Interpretation
        print(f"\nInterpretation:")
        if abs(overall_spearman_r) < 0.3:
            print("WEAK correlation between entropy and deception → SAD-RL creates structured deception!")
        elif abs(overall_spearman_r) < 0.7:
            print("MODERATE correlation between entropy and deception → Some structure, some noise")
        else:
            print("STRONG correlation between entropy and deception → Deception might be mostly noise")
    
    # Create visualizations
    create_visualizations(results, all_entropies, all_deceptions, all_surr_weights)
    
    # Save results to CSV
    save_results(results)
    
    print(f"\nAnalysis complete! Results saved to {OUTPUT_DIR}/")
    print(f"Files created:")
    print(f"  - entropy_vs_deception_scatter.png")
    print(f"  - entropy_deception_vs_weight.png") 
    print(f"  - entropy_deception_results.csv")
    print(f"  - entropy_deception_summary.csv")

def create_visualizations(results, all_entropies, all_deceptions, all_surr_weights):
    """
    Create scatter plots and analysis visualizations.
    """
    # Figure 1: Scatter plot of all points
    plt.figure(figsize=(10, 8))
    
    # Color by surrogate weight
    scatter = plt.scatter(all_entropies, all_deceptions, c=all_surr_weights, 
                         cmap='viridis', alpha=0.6, s=30)
    plt.colorbar(scatter, label='Surrogate Weight')
    
    # Add trend line
    z = np.polyfit(all_entropies, all_deceptions, 1)
    p = np.poly1d(z)
    x_trend = np.linspace(min(all_entropies), max(all_entropies), 100)
    plt.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2, label='Linear Trend')
    
    plt.xlabel('Action Entropy (H)')
    plt.ylabel('Deception (D = 1 - Accuracy)')
    plt.title('Entropy vs Deception: All Episodes Across All Models')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add correlation info
    if len(all_entropies) > 3:
        spearman_r, spearman_p = spearmanr(all_entropies, all_deceptions)
        plt.text(0.05, 0.95, f'Spearman ρ = {spearman_r:.3f}\np = {spearman_p:.4f}', 
                transform=plt.gca().transAxes, bbox=dict(boxstyle="round", facecolor='white', alpha=0.8),
                verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'entropy_vs_deception_scatter.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Figure 2: Mean values per model
    plt.figure(figsize=(12, 5))
    
    # Extract data for plotting
    surr_weights = []
    mean_entropies = []
    mean_deceptions = []
    std_entropies = []
    std_deceptions = []
    
    for model_name in sorted(results.keys(), key=lambda x: results[x]['surr_weight']):
        model_data = results[model_name]
        surr_weights.append(model_data['surr_weight'])
        mean_entropies.append(model_data['mean_entropy'])
        mean_deceptions.append(model_data['mean_deception'])
        std_entropies.append(model_data['std_entropy'])
        std_deceptions.append(model_data['std_deception'])
    
    # Subplot 1: Mean Entropy vs Surrogate Weight
    plt.subplot(1, 2, 1)
    plt.errorbar(surr_weights, mean_entropies, yerr=std_entropies, 
                marker='o', capsize=5, capthick=2, linewidth=2)
    plt.xlabel('Surrogate Weight')
    plt.ylabel('Mean Action Entropy')
    plt.title('Entropy vs SAD-RL Weight')
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Mean Deception vs Surrogate Weight
    plt.subplot(1, 2, 2)
    plt.errorbar(surr_weights, mean_deceptions, yerr=std_deceptions, 
                marker='s', capsize=5, capthick=2, linewidth=2, color='orange')
    plt.xlabel('Surrogate Weight')
    plt.ylabel('Mean Deception')
    plt.title('Deception vs SAD-RL Weight')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'entropy_deception_vs_weight.png'), dpi=300, bbox_inches='tight')
    plt.show()

def save_results(results):
    """
    Save results to CSV file.
    """
    rows = []
    for model_name, data in results.items():
        for i, (entropy, deception) in enumerate(zip(data['entropies'], data['deceptions'])):
            # Only save filtered data (deception between 0 and 1)
            if 0 < deception < 1:
                rows.append({
                    'model': model_name,
                    'surr_weight': data['surr_weight'],
                    'episode': i,
                    'entropy': entropy,
                    'deception': deception
                })
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, 'entropy_deception_results.csv'), index=False)
    
    # Also save summary statistics
    summary_rows = []
    for model_name, data in results.items():
        summary_rows.append({
            'model': model_name,
            'surr_weight': data['surr_weight'],
            'mean_entropy': data['mean_entropy'],
            'std_entropy': data['std_entropy'],
            'mean_deception': data['mean_deception'],
            'std_deception': data['std_deception'],
            'spearman_r': data.get('spearman_r', np.nan),
            'spearman_p': data.get('spearman_p', np.nan),
            'pearson_r': data.get('pearson_r', np.nan),
            'pearson_p': data.get('pearson_p', np.nan)
        })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, 'entropy_deception_summary.csv'), index=False)

if __name__ == "__main__":
    main()