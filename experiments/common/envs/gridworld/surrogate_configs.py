"""
Surrogate Model Configuration Module
=====================================

Defines parameterized configurations for surrogate models used in adversarial testing.
Enables easy experimentation with different surrogate architectures and hyperparameters.

Key Features:
- SurrogateConfig: Base configuration class for all surrogate types
- DTConfig: Decision Tree configuration with parameterizable depth
- Support for Random Forest and Linear Regression placeholders
"""

from dataclasses import dataclass
from typing import Dict, Optional, Literal
import json


@dataclass
class SurrogateConfig:
    """
    Base configuration for surrogate model construction.
    
    Attributes:
        surrogate_type: Type of surrogate ('decision_tree', 'random_forest', 'linear_regression')
        random_state: Seed for reproducibility
        max_training_samples: Maximum historical samples to use for training
        test_split: Fraction of training data to use for evaluation
    """
    surrogate_type: Literal["decision_tree", "random_forest", "linear_regression"]
    random_state: int = 42
    max_training_samples: int = 200
    test_split: float = 0.25
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for CSV logging"""
        return {
            "surrogate_type": self.surrogate_type,
            "random_state": self.random_state,
            "max_training_samples": self.max_training_samples,
        }


@dataclass
class DTConfig(SurrogateConfig):
    """
    Decision Tree surrogate configuration.
    
    Attributes:
        max_depth: Maximum depth of the decision tree
        impurity_measure: Function to measure node impurity ('entropy' or 'gini')
    """
    surrogate_type: Literal["decision_tree"] = "decision_tree"
    max_depth: int = 4
    impurity_measure: str = "entropy"  # 'entropy' or 'gini'
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for CSV logging"""
        base = super().to_dict()
        base["max_depth"] = self.max_depth
        return base


@dataclass
class RFConfig(SurrogateConfig):
    """
    Random Forest surrogate configuration.
    
    Attributes:
        n_trees: Number of decision trees in the forest
        max_depth: Maximum depth of individual trees
        min_samples_split: Minimum samples required to split a node
    """
    surrogate_type: Literal["random_forest"] = "random_forest"
    n_trees: int = 10
    max_depth: int = 4
    min_samples_split: int = 2
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for CSV logging"""
        base = super().to_dict()
        base["n_trees"] = self.n_trees
        base["max_depth"] = self.max_depth
        return base


@dataclass
class LRConfig(SurrogateConfig):
    """
    Linear Regression surrogate configuration.
    
    Attributes:
        learning_rate: Step size for gradient descent
        max_iterations: Maximum iterations for optimization
    """
    surrogate_type: Literal["linear_regression"] = "linear_regression"
    learning_rate: float = 0.01
    max_iterations: int = 100
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for CSV logging"""
        base = super().to_dict()
        base["learning_rate"] = self.learning_rate
        base["max_iterations"] = self.max_iterations
        return base


def create_dt_sweep_configs(depths: list = None) -> Dict[str, DTConfig]:
    """
    Create a set of Decision Tree configurations for capacity sweep.
    
    Args:
        depths: List of max_depth values (default: [2, 4, 6, 8, 10])
    
    Returns:
        Dictionary mapping depth values to DTConfig objects
    
    Example:
        configs = create_dt_sweep_configs(depths=[2, 4, 6, 8])
        # Returns: {2: DTConfig(max_depth=2), 4: DTConfig(max_depth=4), ...}
    """
    if depths is None:
        depths = [2, 4, 6, 8, 10]
    
    return {
        depth: DTConfig(max_depth=depth)
        for depth in depths
    }


def create_default_config(surrogate_type: str = "decision_tree", 
                         max_depth: int = 4) -> SurrogateConfig:
    """
    Create a default configuration for the specified surrogate type.
    
    Args:
        surrogate_type: Type of surrogate model
        max_depth: Maximum depth (only used for decision trees)
    
    Returns:
        Appropriate config object with default parameters
    """
    if surrogate_type == "decision_tree":
        return DTConfig(max_depth=max_depth)
    elif surrogate_type == "random_forest":
        return RFConfig(max_depth=max_depth)
    elif surrogate_type == "linear_regression":
        return LRConfig()
    else:
        raise ValueError(f"Unknown surrogate type: {surrogate_type}")


def config_to_string(config: SurrogateConfig) -> str:
    """
    Create a human-readable string representation of config for logging.
    
    Returns:
        String like "dt_depth=4" or "rf_depth=6_ntrees=10"
    """
    if isinstance(config, DTConfig):
        return f"dt_depth={config.max_depth}"
    elif isinstance(config, RFConfig):
        return f"rf_depth={config.max_depth}_ntrees={config.n_trees}"
    elif isinstance(config, LRConfig):
        return f"lr_maxiter={config.max_iterations}"
    else:
        return f"{config.surrogate_type}"


# Presets for common experimental configurations
PRESETS = {
    "shallow": DTConfig(max_depth=2),
    "default": DTConfig(max_depth=4),
    "medium": DTConfig(max_depth=6),
    "deep": DTConfig(max_depth=10),
}
