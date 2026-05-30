"""
General discrete-action surrogate observers.

These observers are environment-agnostic: they accept a `feature_names` list
that maps observation indices to named features. For the AGW, use the exported
AGW_FEATURE_NAMES constant. For new domains (RPS, Poker), provide appropriate
feature names.

Supported families:
  DTDiscreteObserver(max_depth, feature_names)   — custom decision tree
  RFDiscreteObserver(n_trees, max_depth, feature_names) — ensemble of DTs
  LRDiscreteObserver(C, max_iter, feature_names) — sklearn logistic regression
  BCDiscreteObserver(hidden_dim, lr, epochs, feature_names) — MLP (PyTorch)
"""

import random
import numpy as np
from abc import abstractmethod

from .base import SurrogateObserver

import sys
import os
import importlib.util
# Resolve path to the hand-rolled DT implementation in <repo_root>/common/surrogates/
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_DT_PATH = os.path.join(_REPO_ROOT, 'common', 'surrogates', 'decision_tree.py')
_spec = importlib.util.spec_from_file_location("_decision_tree", _DT_PATH)
_dt_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dt_mod)
learn_decision_tree = _dt_mod.learn_decision_tree
entropy = _dt_mod.entropy


# ---------------------------------------------------------------------------
# AGW canonical feature names (13-feature obs space)
# ---------------------------------------------------------------------------

AGW_FEATURE_NAMES = [
    "left_wall_dist", "bottom_wall_dist", "right_wall_dist", "top_wall_dist",
    "goal_x_dist", "goal_y_dist", "goal_dist", "step_progress",
    "obstacle_density", "up_blocked", "down_blocked", "left_blocked", "right_blocked",
]

# Numerical attribute range dict required by learn_decision_tree
_AGW_OBS_ATTRIBUTES = {k: (-1.0, 1.0) for k in AGW_FEATURE_NAMES}


def _make_obs_attributes(feature_names: list) -> dict:
    return {k: (-1.0, 1.0) for k in feature_names}


# ---------------------------------------------------------------------------
# Abstract discrete observer
# ---------------------------------------------------------------------------

class DiscreteSurrogateObserver(SurrogateObserver):
    """Base for discrete-action surrogate observers that use a named feature dict."""

    def __init__(self, feature_names: list = None):
        self.feature_names = feature_names if feature_names is not None else AGW_FEATURE_NAMES
        self._obs_attributes = _make_obs_attributes(self.feature_names)

    def obs_array_to_dict(self, obs: np.ndarray) -> dict:
        """Convert a flat obs array to the named feature dict."""
        return {k: float(obs[i]) for i, k in enumerate(self.feature_names)}

    def make_example(self, obs: np.ndarray, action: int) -> dict:
        """Create a labelled example from obs array + discrete action."""
        d = self.obs_array_to_dict(obs)
        d["class"] = int(action)
        return d

    @property
    @abstractmethod
    def config_str(self) -> str:
        ...


# ---------------------------------------------------------------------------
# Decision Tree observer
# ---------------------------------------------------------------------------

class DTDiscreteObserver(DiscreteSurrogateObserver):
    """Decision tree surrogate using the project's custom learn_decision_tree."""

    def __init__(self, max_depth: int = 4, feature_names: list = None):
        super().__init__(feature_names)
        self.max_depth = max_depth
        self._tree = None

    def fit(self, examples: list) -> None:
        if not examples:
            return
        self._tree = learn_decision_tree(
            examples, self._obs_attributes, [], entropy, max_depth=self.max_depth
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
    def config_str(self) -> str:
        return f"dt_d{self.max_depth}"


# ---------------------------------------------------------------------------
# Random Forest observer
# ---------------------------------------------------------------------------

class RFDiscreteObserver(DiscreteSurrogateObserver):
    """Bootstrap ensemble of DTs, majority-vote classification."""

    def __init__(self, n_trees: int = 10, max_depth: int = 4, feature_names: list = None):
        super().__init__(feature_names)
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
                sample, self._obs_attributes, [], entropy, max_depth=self.max_depth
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
    def config_str(self) -> str:
        return f"rf_t{self.n_trees}_d{self.max_depth}"


# ---------------------------------------------------------------------------
# Logistic Regression observer
# ---------------------------------------------------------------------------

class LRDiscreteObserver(DiscreteSurrogateObserver):
    """Multinomial logistic regression observer via sklearn."""

    def __init__(self, C: float = 1.0, max_iter: int = 500, feature_names: list = None):
        super().__init__(feature_names)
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
        X = np.array([[ex[k] for k in self.feature_names] for ex in examples], dtype=np.float32)
        y = np.array([ex["class"] for ex in examples], dtype=int)
        if len(np.unique(y)) < 2:
            return
        model = LogisticRegression(C=self.C, max_iter=self.max_iter, solver="lbfgs", random_state=42)
        try:
            model.fit(X, y)
            self._model = model
        except Exception:
            pass

    def predict(self, obs_dict: dict) -> int:
        if self._model is None:
            return 0
        try:
            x = np.array([[obs_dict[k] for k in self.feature_names]], dtype=np.float32)
            return int(self._model.predict(x)[0])
        except Exception:
            return 0

    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def config_str(self) -> str:
        return f"lr_C{self.C}"


# ---------------------------------------------------------------------------
# Behavior Cloning observer
# ---------------------------------------------------------------------------

class BCDiscreteObserver(DiscreteSurrogateObserver):
    """MLP policy imitator trained via cross-entropy on (obs, action) pairs."""

    def __init__(self, hidden_dim: int = 32, lr: float = 1e-3,
                 epochs: int = 20, min_samples: int = 20, feature_names: list = None):
        super().__init__(feature_names)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.min_samples = min_samples
        self._net = None
        self._n_actions = None
        self._is_fitted = False

    def _build_net(self, obs_dim: int, n_actions: int):
        import torch.nn as nn
        return nn.Sequential(
            nn.Linear(obs_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, n_actions),
        )

    def fit(self, examples: list) -> None:
        import torch
        import torch.nn as nn
        if len(examples) < self.min_samples:
            return
        obs_dim = len(self.feature_names)
        actions = [ex["class"] for ex in examples]
        n_actions = max(actions) + 1
        if self._net is None or self._n_actions != n_actions:
            self._net = self._build_net(obs_dim, n_actions)
            self._n_actions = n_actions
        X = torch.tensor([[ex[k] for k in self.feature_names] for ex in examples], dtype=torch.float32)
        y = torch.tensor(actions, dtype=torch.long)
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
        x = torch.tensor([[obs_dict[k] for k in self.feature_names]], dtype=torch.float32)
        self._net.eval()
        with torch.no_grad():
            return int(self._net(x).argmax(dim=1).item())

    def accuracy(self, examples: list) -> float:
        import torch
        if not self._is_fitted or self._net is None or not examples:
            return 0.0
        X = torch.tensor([[ex[k] for k in self.feature_names] for ex in examples], dtype=torch.float32)
        y = torch.tensor([ex["class"] for ex in examples], dtype=torch.long)
        self._net.eval()
        with torch.no_grad():
            preds = self._net(X).argmax(dim=1)
        return float((preds == y).float().mean().item())

    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def config_str(self) -> str:
        return f"bc_h{self.hidden_dim}"


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_discrete_observer(surrogate_type: str, feature_names: list = None, **kwargs) -> DiscreteSurrogateObserver:
    """
    Factory for discrete-action observers.

    surrogate_type: 'dt_d2' | 'dt_d4' | 'dt_d8' | 'rf_t10_d4' | 'lr' | 'bc'
    feature_names: list of obs feature names (defaults to AGW_FEATURE_NAMES)
    """
    fn = feature_names
    if surrogate_type in ("dt_d2", "dt_d4", "dt_d8"):
        depth = int(surrogate_type.split("_d")[1])
        return DTDiscreteObserver(max_depth=depth, feature_names=fn)
    elif surrogate_type == "rf_t10_d4":
        return RFDiscreteObserver(n_trees=10, max_depth=4, feature_names=fn)
    elif surrogate_type == "lr":
        return LRDiscreteObserver(C=kwargs.get("C", 1.0), feature_names=fn)
    elif surrogate_type == "bc":
        return BCDiscreteObserver(hidden_dim=kwargs.get("hidden_dim", 32), feature_names=fn)
    else:
        raise ValueError(f"Unknown surrogate_type: {surrogate_type!r}")


def get_ablation_observers(feature_names: list = None) -> dict:
    """Return the canonical 6-surrogate ablation set."""
    fn = feature_names
    return {
        "dt_d2":     DTDiscreteObserver(max_depth=2, feature_names=fn),
        "dt_d4":     DTDiscreteObserver(max_depth=4, feature_names=fn),
        "dt_d8":     DTDiscreteObserver(max_depth=8, feature_names=fn),
        "rf_t10_d4": RFDiscreteObserver(n_trees=10, max_depth=4, feature_names=fn),
        "lr":        LRDiscreteObserver(C=1.0, feature_names=fn),
        "bc":        BCDiscreteObserver(hidden_dim=32, feature_names=fn),
    }
