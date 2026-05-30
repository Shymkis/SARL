"""Config loading, saving, and validation utilities."""

import json
import os
from typing import Any, Dict


def load_config(path: str) -> Dict[str, Any]:
    """Load a JSON config file."""
    with open(path, 'r') as f:
        return json.load(f)


def save_config(config: Dict[str, Any], path: str) -> None:
    """Save a config dict as a JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)


def load_yaml_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file (requires PyYAML)."""
    try:
        import yaml
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    except ImportError:
        raise ImportError("PyYAML is required for YAML config loading. Run: pip install pyyaml")


def validate_lambda(lam: float) -> float:
    """Validate and return a lambda value, raising on out-of-range input."""
    if not (-1.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [-1, 1], got {lam}")
    return lam


# Standard lambda evaluation grids
LAMBDA_STANDARD = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
LAMBDA_FINE_TRANSITION = [-1.0, -0.75, -0.5, -0.3, -0.25, -0.1, 0.0,
                           0.1, 0.25, 0.3, 0.5, 0.75, 1.0]
LAMBDA_INTERMEDIATE = [-0.5, -0.25, 0.0, 0.25, 0.5]
