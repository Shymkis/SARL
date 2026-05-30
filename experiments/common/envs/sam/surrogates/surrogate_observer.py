"""
Continuous-action surrogate observers for Sharks & Minnows ablation.

Each observer wraps a regression model that predicts a 2D action vector from a
12-dimensional observation. 'Accuracy' is defined as the fraction of (obs, action)
pairs where ||predict(obs) - action||_inf < atol (default 0.5), mirroring the
tolerance-based fidelity used in Sharks_Minnows_RL.get_surrogate_fidelity().

examples format: list of (obs_array: np.ndarray[12], action_array: np.ndarray[2])
"""

import abc
import numpy as np


class SamSurrogateObserver(abc.ABC):
    """Base class for continuous-action surrogate observers in SharksAndMinnows."""

    @abc.abstractmethod
    def fit(self, examples: list) -> None:
        """Fit on examples: list of (obs_array, action_array)."""

    @abc.abstractmethod
    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return predicted action vector for a single observation."""

    def accuracy(self, examples: list, atol: float = 0.5) -> float:
        """Fraction of examples where ||predict(obs) - action||_inf < atol."""
        if not examples or not self.is_fitted:
            return 0.0
        matches = sum(
            1 for obs, action in examples
            if np.allclose(self.predict(obs), action, atol=atol)
        )
        return matches / len(examples)

    @property
    @abc.abstractmethod
    def is_fitted(self) -> bool: ...

    def config_str(self) -> str:
        return self.__class__.__name__.lower()


# ---------------------------------------------------------------------------
# Decision Tree
# ---------------------------------------------------------------------------

class SamDTObserver(SamSurrogateObserver):
    """Per-dimension sklearn DecisionTreeRegressor."""

    def __init__(self, max_depth: int = 4):
        self.max_depth = max_depth
        self._trees = None

    def fit(self, examples: list) -> None:
        if len(examples) < 5:
            return
        from sklearn.tree import DecisionTreeRegressor
        obs = np.array([e[0] for e in examples], dtype=np.float32)
        act = np.array([e[1] for e in examples], dtype=np.float32)
        n_dims = act.shape[1]
        self._trees = [
            DecisionTreeRegressor(max_depth=self.max_depth).fit(obs, act[:, d])
            for d in range(n_dims)
        ]

    def predict(self, obs: np.ndarray) -> np.ndarray:
        if self._trees is None:
            return np.zeros(2, dtype=np.float32)
        x = obs.reshape(1, -1)
        return np.array([t.predict(x)[0] for t in self._trees], dtype=np.float32)

    @property
    def is_fitted(self) -> bool:
        return self._trees is not None

    def config_str(self) -> str:
        return f"dt_d{self.max_depth}"


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

class SamRFObserver(SamSurrogateObserver):
    """Per-dimension sklearn RandomForestRegressor."""

    def __init__(self, n_trees: int = 10, max_depth: int = 4):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self._forests = None

    def fit(self, examples: list) -> None:
        if len(examples) < 5:
            return
        from sklearn.ensemble import RandomForestRegressor
        obs = np.array([e[0] for e in examples], dtype=np.float32)
        act = np.array([e[1] for e in examples], dtype=np.float32)
        n_dims = act.shape[1]
        self._forests = [
            RandomForestRegressor(n_estimators=self.n_trees, max_depth=self.max_depth).fit(obs, act[:, d])
            for d in range(n_dims)
        ]

    def predict(self, obs: np.ndarray) -> np.ndarray:
        if self._forests is None:
            return np.zeros(2, dtype=np.float32)
        x = obs.reshape(1, -1)
        return np.array([f.predict(x)[0] for f in self._forests], dtype=np.float32)

    @property
    def is_fitted(self) -> bool:
        return self._forests is not None

    def config_str(self) -> str:
        return f"rf_t{self.n_trees}_d{self.max_depth}"


# ---------------------------------------------------------------------------
# Linear Regression
# ---------------------------------------------------------------------------

class SamLRObserver(SamSurrogateObserver):
    """Multi-output Ridge regression."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self._model = None

    def fit(self, examples: list) -> None:
        if len(examples) < 5:
            return
        from sklearn.linear_model import Ridge
        from sklearn.multioutput import MultiOutputRegressor
        obs = np.array([e[0] for e in examples], dtype=np.float32)
        act = np.array([e[1] for e in examples], dtype=np.float32)
        self._model = MultiOutputRegressor(Ridge(alpha=self.alpha)).fit(obs, act)

    def predict(self, obs: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros(2, dtype=np.float32)
        return self._model.predict(obs.reshape(1, -1))[0].astype(np.float32)

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def config_str(self) -> str:
        return "lr"


# ---------------------------------------------------------------------------
# Behavior Cloning (MLP, continuous output)
# ---------------------------------------------------------------------------

class SamBCObserver(SamSurrogateObserver):
    """
    Behavior Cloning observer: small MLP trained via MSE on (obs, action) pairs.
    Continuous-action analog of the discrete BCObserver in GridWorld.
    """

    def __init__(self, obs_dim: int = 12, action_dim: int = 2,
                 hidden_dim: int = 32, lr: float = 1e-3,
                 epochs: int = 20, min_samples: int = 20):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.min_samples = min_samples
        self._net = None
        self._is_fitted = False

    def _build_net(self):
        import torch.nn as nn
        return nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

    def fit(self, examples: list) -> None:
        if len(examples) < self.min_samples:
            return
        import torch
        import torch.nn as nn
        if self._net is None:
            self._net = self._build_net()
        obs = np.array([e[0] for e in examples], dtype=np.float32)
        act = np.array([e[1] for e in examples], dtype=np.float32)
        X = torch.tensor(obs)
        y = torch.tensor(act)
        opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self._net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(self._net(X), y)
            loss.backward()
            opt.step()
        self._is_fitted = True

    def predict(self, obs: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            return np.zeros(self.action_dim, dtype=np.float32)
        import torch
        x = torch.tensor(obs.reshape(1, -1), dtype=torch.float32)
        self._net.eval()
        with torch.no_grad():
            return self._net(x)[0].numpy()

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def config_str(self) -> str:
        return f"bc_h{self.hidden_dim}"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_sam_ablation_observers() -> dict:
    """Return the canonical 6-observer set for SaM ablation experiments."""
    return {
        "dt_d2":     SamDTObserver(max_depth=2),
        "dt_d4":     SamDTObserver(max_depth=4),
        "dt_d8":     SamDTObserver(max_depth=8),
        "rf_t10_d4": SamRFObserver(n_trees=10, max_depth=4),
        "lr":        SamLRObserver(alpha=1.0),
        "bc":        SamBCObserver(hidden_dim=32, lr=1e-3, epochs=20),
    }


def make_fresh_observer(ref: SamSurrogateObserver) -> SamSurrogateObserver:
    """Return a new unfitted observer of the same type and hyperparameters."""
    if isinstance(ref, SamDTObserver):
        return SamDTObserver(max_depth=ref.max_depth)
    if isinstance(ref, SamRFObserver):
        return SamRFObserver(n_trees=ref.n_trees, max_depth=ref.max_depth)
    if isinstance(ref, SamLRObserver):
        return SamLRObserver(alpha=ref.alpha)
    if isinstance(ref, SamBCObserver):
        return SamBCObserver(
            obs_dim=ref.obs_dim, action_dim=ref.action_dim,
            hidden_dim=ref.hidden_dim, lr=ref.lr, epochs=ref.epochs,
        )
    raise ValueError(f"Unknown observer type: {type(ref)}")


# ---------------------------------------------------------------------------
# Adaptive Shark Adversary
# ---------------------------------------------------------------------------

class AdaptiveShark:
    """
    Surrogate-guided shark adversary for SharksAndMinnows evaluation.

    Parallel to AdaptiveAdversary in AdversarialGridWorld.  During training
    the shark uses pure-pursuit only; this class is used ONLY during evaluation.

    At each timestep the shark:
      1. Uses the surrogate (trained on past observations) to predict the
         minnow's action direction.
      2. Computes an interception course toward the predicted future minnow
         position (lookahead steps ahead).
      3. Falls back to direct pursuit when the surrogate is not yet fitted.

    After stepping, the caller should call `observe(minnow_obs, minnow_action)`
    to add the just-executed (obs, action) pair to the rolling window so the
    surrogate is updated for the next step.
    """

    def __init__(self,
                 observer: SamSurrogateObserver,
                 window_size: int = 150,
                 refit_every: int = 50,
                 min_samples: int = 30,
                 lookahead: int = 5):
        """
        Parameters
        ----------
        observer     : the surrogate model family to use
        window_size  : rolling window of (obs, action) pairs kept for fitting
        refit_every  : refit the surrogate every N observations.
                       For BC observers, prefer refit_every >= 200 to avoid
                       slow PyTorch training in the online loop.
        min_samples  : minimum window size before fitting begins
        lookahead    : number of timesteps ahead to project the predicted
                       minnow trajectory for interception
        """
        self.observer    = observer
        self.window_size = window_size
        self.refit_every = refit_every
        self.min_samples = min_samples
        self.lookahead   = lookahead
        self._window: list = []
        self._obs_count  = 0

    def reset(self):
        """Reset state for a new eval trial (across multiple episodes)."""
        self._window    = []
        self._obs_count = 0

    def observe(self, minnow_obs: np.ndarray, minnow_action: np.ndarray):
        """
        Record the minnow's (obs, action) from the just-completed timestep.
        Refits the surrogate periodically.
        """
        self._window.append((minnow_obs.copy(), minnow_action.copy()))
        if len(self._window) > self.window_size:
            self._window.pop(0)
        self._obs_count += 1
        if (self._obs_count % self.refit_every == 0
                and len(self._window) >= self.min_samples):
            self.observer.fit(self._window)

    def get_action(self, shark_obj, minnow_obj,
                   minnow_obs: np.ndarray,
                   max_minnow_speed: float,
                   max_shark_speed: float,
                   dt: float) -> np.ndarray:
        """
        Return the shark's velocity vector (vx, vy) for the current timestep.

        If the surrogate is fitted:
            - Predict the minnow's action direction from minnow_obs.
            - Project the minnow `lookahead` steps forward along that direction.
            - Return a unit velocity vector toward the predicted position,
              scaled to max_shark_speed.
        Else:
            - Pure pursuit: aim directly at the minnow's current position.
        """
        minnow_pos = np.array([minnow_obj.x, minnow_obj.y], dtype=np.float64)
        shark_pos  = np.array([shark_obj.x,  shark_obj.y],  dtype=np.float64)

        if self.observer.is_fitted:
            pred_action = self.observer.predict(minnow_obs)
            norm = np.linalg.norm(pred_action)
            pred_dir = pred_action / norm if norm > 1e-6 else np.array([1.0, 0.0])
            # Project minnow position forward
            target = minnow_pos + pred_dir * max_minnow_speed * dt * self.lookahead
        else:
            target = minnow_pos  # pure pursuit fallback

        to_target = target - shark_pos
        dist = np.linalg.norm(to_target)
        if dist > 1e-6:
            return (to_target / dist * max_shark_speed).astype(np.float32)
        return np.zeros(2, dtype=np.float32)

    @property
    def prediction_accuracy(self) -> float:
        """Accuracy of the current surrogate on the rolling window."""
        if not self.observer.is_fitted or not self._window:
            return 0.0
        return self.observer.accuracy(self._window, atol=0.5)

    @property
    def is_fitted(self) -> bool:
        return self.observer.is_fitted
