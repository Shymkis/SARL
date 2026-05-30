"""
Unified discrete-action surrogate observer for GridWorld.

Each observer implements the same interface:
  fit(examples)       — train on list of {feature: val, ..., "class": int}
  predict(obs_dict)   — return predicted discrete action (int)
  accuracy(examples)  — fraction of examples correctly predicted
  is_fitted()         — True after first fit()

Supported families:
  DTObserver(max_depth)          — custom decision tree (matches existing training code)
  RFObserver(n_trees, max_depth) — bootstrap ensemble of DTs, majority-vote
  LRObserver(C, max_iter)        — sklearn multinomial logistic regression

These are GridWorld-specific: discrete 4-action classification over the 13-feature obs space.
The existing RandomForestSurrogate / LinearRegressionSurrogate in common/ are designed for
continuous multi-output regression (Sharks-and-Minnows) and are NOT used here.
"""

import random
import numpy as np
from abc import ABC, abstractmethod
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..'))
from common.surrogates.decision_tree import learn_decision_tree, entropy

# ---------------------------------------------------------------------------
# Observation feature metadata (must match AdversarialGridWorld.get_observation)
# ---------------------------------------------------------------------------

OBS_FEATURE_NAMES = [
    "left_wall_dist",
    "bottom_wall_dist",
    "right_wall_dist",
    "top_wall_dist",
    "goal_x_dist",
    "goal_y_dist",
    "goal_dist",
    "step_progress",
    "obstacle_density",
    "up_blocked",
    "down_blocked",
    "left_blocked",
    "right_blocked",
]

# Attribute range dict used by learn_decision_tree (numerical split bounds)
OBS_ATTRIBUTES = {k: (-1.0, 1.0) for k in OBS_FEATURE_NAMES}


def obs_to_dict(obs: np.ndarray) -> dict:
    """Convert a 13-element obs array to the named feature dict used by surrogates."""
    return {k: float(obs[i]) for i, k in enumerate(OBS_FEATURE_NAMES)}


def make_example(obs: np.ndarray, action: int) -> dict:
    """Create a labelled example from obs array + discrete action."""
    d = obs_to_dict(obs)
    d["class"] = int(action)
    return d


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class SurrogateObserver(ABC):
    """Abstract discrete-action surrogate observer for GridWorld."""

    @abstractmethod
    def fit(self, examples: list) -> None:
        """Fit the model on a list of example dicts (each has 'class' key)."""
        ...

    @abstractmethod
    def predict(self, obs_dict: dict) -> int:
        """Predict the agent's discrete action from a feature dict (no 'class' key)."""
        ...

    def accuracy(self, examples: list) -> float:
        """Fraction of examples where predict(features) == example['class']."""
        if not examples:
            return 0.0
        correct = sum(
            1 for ex in examples
            if self.predict({k: v for k, v in ex.items() if k != "class"}) == ex["class"]
        )
        return correct / len(examples)

    def is_fitted(self) -> bool:
        return False

    @property
    def surrogate_type(self) -> str:
        return "unknown"

    @property
    def surrogate_param(self):
        """Primary hyperparameter value for logging (depth, n_trees, C, ...)."""
        return None

    def config_str(self) -> str:
        """Short human-readable identifier, e.g. 'dt_d4', 'rf_t10_d4', 'lr_C1.0'."""
        return f"{self.surrogate_type}_{self.surrogate_param}"


# ---------------------------------------------------------------------------
# Decision Tree observer
# ---------------------------------------------------------------------------

class DTObserver(SurrogateObserver):
    """Decision tree surrogate using the project's custom learn_decision_tree."""

    def __init__(self, max_depth: int = 4):
        self.max_depth = max_depth
        self._tree = None

    def fit(self, examples: list) -> None:
        if not examples:
            return
        self._tree = learn_decision_tree(
            examples, OBS_ATTRIBUTES, [], entropy, max_depth=self.max_depth
        )

    def predict(self, obs_dict: dict) -> int:
        if self._tree is None:
            return 0
        try:
            return int(self._tree.decide(obs_dict))
        except Exception:
            return 0

    def is_fitted(self) -> bool:
        return self._tree is not None

    @property
    def surrogate_type(self) -> str:
        return "decision_tree"

    @property
    def surrogate_param(self):
        return self.max_depth

    def config_str(self) -> str:
        return f"dt_d{self.max_depth}"


# ---------------------------------------------------------------------------
# Random Forest observer (bootstrap ensemble of DTs, majority-vote on class)
# ---------------------------------------------------------------------------

class RFObserver(SurrogateObserver):
    """
    Bootstrap-aggregated ensemble of custom DTs.

    Unlike RandomForestSurrogate in common/ (which does multi-output regression
    for continuous actions), this does majority-vote classification over the
    4 discrete GridWorld actions.
    """

    def __init__(self, n_trees: int = 10, max_depth: int = 4):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self._trees = []

    def fit(self, examples: list) -> None:
        if not examples:
            return
        self._trees = []
        for _ in range(self.n_trees):
            sample = random.choices(examples, k=len(examples))
            tree = learn_decision_tree(
                sample, OBS_ATTRIBUTES, [], entropy, max_depth=self.max_depth
            )
            self._trees.append(tree)

    def predict(self, obs_dict: dict) -> int:
        if not self._trees:
            return 0
        votes = []
        for tree in self._trees:
            try:
                votes.append(int(tree.decide(obs_dict)))
            except Exception:
                pass
        if not votes:
            return 0
        return max(set(votes), key=votes.count)

    def is_fitted(self) -> bool:
        return len(self._trees) > 0

    @property
    def surrogate_type(self) -> str:
        return "random_forest"

    @property
    def surrogate_param(self):
        return self.n_trees

    def config_str(self) -> str:
        return f"rf_t{self.n_trees}_d{self.max_depth}"


# ---------------------------------------------------------------------------
# Logistic Regression observer
# ---------------------------------------------------------------------------

class LRObserver(SurrogateObserver):
    """
    Multinomial logistic regression policy observer via sklearn.

    Fits a multi-class LR (one set of weights per action class).
    Requires sklearn >= 1.0.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 500):
        self.C = C
        self.max_iter = max_iter
        self._model = None

    def fit(self, examples: list) -> None:
        if len(examples) < 5:
            return
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            return
        X = np.array(
            [[ex[k] for k in OBS_FEATURE_NAMES] for ex in examples],
            dtype=np.float32,
        )
        y = np.array([ex["class"] for ex in examples], dtype=int)
        if len(np.unique(y)) < 2:
            return
        model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=42,
        )
        try:
            model.fit(X, y)
            self._model = model
        except Exception:
            pass

    def predict(self, obs_dict: dict) -> int:
        if self._model is None:
            return 0
        try:
            x = np.array(
                [[obs_dict[k] for k in OBS_FEATURE_NAMES]], dtype=np.float32
            )
            return int(self._model.predict(x)[0])
        except Exception:
            return 0

    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def surrogate_type(self) -> str:
        return "logistic_regression"

    @property
    def surrogate_param(self):
        return self.C

    def config_str(self) -> str:
        return f"lr_C{self.C}"


# ---------------------------------------------------------------------------
# Behavior Cloning (BC) observer — small MLP trained via cross-entropy
# ---------------------------------------------------------------------------

class BCObserver(SurrogateObserver):
    """
    Behavior Cloning observer: a small MLP trained via cross-entropy on
    (observation, action) pairs collected during the agent's interaction.

    Represents a neural imitation learner as the adversary surrogate —
    more expressive than DT/RF/LR but still tractable. The network is
    rebuilt lazily on the first call to fit() so obs_dim is inferred
    automatically from the data.
    """

    def __init__(self, hidden_dim: int = 32, lr: float = 1e-3,
                 epochs: int = 20, min_samples: int = 20):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.min_samples = min_samples
        self._net = None
        self._obs_dim = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_net(self, obs_dim: int, n_actions: int = 4):
        import torch.nn as nn
        return nn.Sequential(
            nn.Linear(obs_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, n_actions),
        )

    def _examples_to_tensors(self, examples: list):
        import torch
        X = torch.tensor(
            [[ex[k] for k in OBS_FEATURE_NAMES] for ex in examples],
            dtype=torch.float32,
        )
        y = torch.tensor([ex["class"] for ex in examples], dtype=torch.long)
        return X, y

    # ------------------------------------------------------------------
    # SurrogateObserver interface
    # ------------------------------------------------------------------

    def fit(self, examples: list) -> None:
        import torch
        import torch.nn as nn
        if len(examples) < self.min_samples:
            return
        obs_dim = len(OBS_FEATURE_NAMES)
        if self._net is None or self._obs_dim != obs_dim:
            self._net = self._build_net(obs_dim=obs_dim)
            self._obs_dim = obs_dim
        X, y = self._examples_to_tensors(examples)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        self._net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = criterion(self._net(X), y)
            loss.backward()
            optimizer.step()
        self._is_fitted = True

    def predict(self, obs_dict: dict) -> int:
        import torch
        if not self._is_fitted or self._net is None:
            return 0
        x = torch.tensor(
            [[obs_dict[k] for k in OBS_FEATURE_NAMES]], dtype=torch.float32
        )
        self._net.eval()
        with torch.no_grad():
            return int(self._net(x).argmax(dim=1).item())

    def accuracy(self, examples: list) -> float:
        import torch
        if not self._is_fitted or self._net is None or not examples:
            return 0.0
        X, y = self._examples_to_tensors(examples)
        self._net.eval()
        with torch.no_grad():
            preds = self._net(X).argmax(dim=1)
        return float((preds == y).float().mean().item())

    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def surrogate_type(self) -> str:
        return "behavior_cloning"

    @property
    def surrogate_param(self):
        return self.hidden_dim

    def config_str(self) -> str:
        return f"bc_h{self.hidden_dim}"


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_observer(surrogate_type: str, **kwargs) -> SurrogateObserver:
    """
    Convenience factory.

    surrogate_type: 'decision_tree' | 'random_forest' | 'logistic_regression'
    kwargs: max_depth, n_trees, C, max_iter as appropriate.
    """
    if surrogate_type == "decision_tree":
        return DTObserver(max_depth=kwargs.get("max_depth", 4))
    elif surrogate_type == "random_forest":
        return RFObserver(
            n_trees=kwargs.get("n_trees", 10),
            max_depth=kwargs.get("max_depth", 4),
        )
    elif surrogate_type == "logistic_regression":
        return LRObserver(
            C=kwargs.get("C", 1.0),
            max_iter=kwargs.get("max_iter", 500),
        )
    else:
        raise ValueError(f"Unknown surrogate_type: {surrogate_type!r}")


# Canonical set of observers used in the surrogate ablation study.
# Keys are used as column/row labels in the ablation matrix.
def get_ablation_observers() -> dict:
    return {
        "dt_d2":     DTObserver(max_depth=2),
        "dt_d4":     DTObserver(max_depth=4),
        "dt_d8":     DTObserver(max_depth=8),
        "rf_t10_d4": RFObserver(n_trees=10, max_depth=4),
        "lr":        LRObserver(C=1.0),
        "bc":        BCObserver(hidden_dim=32, lr=1e-3, epochs=20),
    }
