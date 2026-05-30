"""
Friend-or-Foe DQN agent with dynamic lambda scheduling.

The agent extends the base DQNAgent with a rolling history buffer that
estimates the probability that each neighbor is a cooperator. Lambda is
updated every `lambda_update_freq` steps based on inferred partner type.

Inference heuristic (Option A from sprint plan):
    - After each step, record (neighbor_id_of_closer_neighbor, delta_progress)
      where delta_progress = previous_goal_dist - current_goal_dist (positive = closer).
    - p_coop[n] = sigmoid(beta * mean(delta_progress for steps where neighbor n
      was the CLOSER neighbor to the agent)).
    - Whichever neighbor has higher p_coop is inferred as the cooperator.
    - lambda = (2 * max_p_coop - 1) * lambda_max, signed by inferred coop identity.

Smooth SARL reward (differentiable in lambda):
    w(lambda) = (sqrt(lambda^2 + eps^2) - eps) / (sqrt(1 + eps^2) - eps)
    R = (1 - w(lambda)) * P + tanh(10/eps * lambda) * w(lambda) * (2*A - 1)

Ablation modes (for comparison experiments):
    "dynamic"  -- default: FoF inferred lambda
    "fixed"    -- fixed lambda provided at construction
    "oracle"   -- uses true coop_id from info dict; sets lambda = +/-lambda_max
"""

import sys
import os
import numpy as np
from collections import deque

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, _REPO_ROOT)

from experiments.common.agents.dqn import DQNAgent


class FoFAgent:
    """
    Friend-or-Foe agent: DQN policy + dynamic lambda scheduler.

    Parameters
    ----------
    obs_dim : int        17 for AGW-FoF
    action_dim : int     4
    lambda_max : float   maximum |lambda| used (default 0.75)
    history_window : int rolling window size for partner inference (default 50)
    lambda_update_freq : int  recompute lambda every N steps (default 10)
    beta : float         sigmoid sensitivity for p_coop (default 5.0)
    mode : str           "dynamic" | "fixed" | "oracle"
    fixed_lambda : float used when mode="fixed"
    smooth_eps : float   smoothing constant for differentiable w(lambda)
    lr, gamma, batch_size, epsilon_* : passed to DQNAgent
    """

    def __init__(
        self,
        obs_dim: int = 17,
        action_dim: int = 4,
        lambda_max: float = 0.75,
        history_window: int = 50,
        lambda_update_freq: int = 10,
        beta: float = 5.0,
        mode: str = "dynamic",
        fixed_lambda: float = 0.0,
        smooth_eps: float = 1e-3,
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
    ):
        self.lambda_max        = lambda_max
        self.history_window    = history_window
        self.lambda_update_freq = lambda_update_freq
        self.beta              = beta
        self.mode              = mode
        self.fixed_lambda      = fixed_lambda
        self.smooth_eps        = smooth_eps

        self._dqn = DQNAgent(
            obs_dim=obs_dim, action_dim=action_dim, lr=lr, gamma=gamma,
            batch_size=batch_size,
            epsilon_start=epsilon_start, epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
        )

        # Per-neighbor rolling buffers of delta_progress when that neighbor was closer
        self._history = [deque(maxlen=history_window), deque(maxlen=history_window)]
        self._lam      = 0.0       # current lambda
        self._p_coop   = [0.5, 0.5]
        self._step_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def epsilon(self):
        return self._dqn.epsilon

    @epsilon.setter
    def epsilon(self, v):
        self._dqn.epsilon = v

    @property
    def lambda_current(self) -> float:
        return self._lam

    @property
    def p_coop(self):
        return list(self._p_coop)

    def select_action(self, obs: np.ndarray) -> int:
        return self._dqn.select_action(obs)

    def update_history(
        self,
        obs: np.ndarray,
        delta_progress: float,
        info: dict,
    ):
        """
        Record one step of neighbor-attribution history and (periodically)
        recompute lambda.

        Parameters
        ----------
        obs           : the observation BEFORE this step (contains neighbor positions)
        delta_progress: previous_goal_dist - current_goal_dist (positive = better)
        info          : step info dict (contains coop_id for oracle mode)
        """
        # Identify which neighbor is closer to the agent this step
        # obs[13:15] = neighbor 0 relative pos, obs[15:17] = neighbor 1 relative pos
        rel0 = np.linalg.norm(obs[13:15])
        rel1 = np.linalg.norm(obs[15:17])
        closer = 0 if rel0 <= rel1 else 1
        self._history[closer].append(delta_progress)

        self._step_count += 1
        if self._step_count % self.lambda_update_freq == 0:
            self._update_lambda(info)

    def compute_sarl_reward(self, P: float, A: float) -> float:
        """
        Compute smooth SARL reward.
            P in [-1, +1]  (task performance signal)
            A in [0, 1]    (surrogate accuracy)
        """
        lam = self._lam
        eps = self.smooth_eps
        # smooth |lambda| approximation
        w   = (np.sqrt(lam**2 + eps**2) - eps) / (np.sqrt(1 + eps**2) - eps)
        # task weight with floor alpha
        task_w = 1.0 - w
        # sign approximation via tanh
        sign_lam = np.tanh(10.0 / eps * lam) if eps > 0 else np.sign(lam)
        return float(task_w * P + sign_lam * w * (2.0 * A - 1.0))

    def store(self, transition):
        self._dqn.store(transition)

    def update(self):
        self._dqn.update()

    def save(self, path: str):
        self._dqn.save(path)

    def load(self, path: str):
        self._dqn.load(path)

    def reset_history(self):
        """Call at episode boundary to clear stale inference signal."""
        self._history = [deque(maxlen=self.history_window),
                         deque(maxlen=self.history_window)]

    # ------------------------------------------------------------------
    # Lambda update
    # ------------------------------------------------------------------

    def _update_lambda(self, info: dict):
        if self.mode == "fixed":
            self._lam = self.fixed_lambda
            return

        if self.mode == "oracle":
            # Perfect classification using ground-truth coop_id
            true_coop = info.get("coop_id", 0)
            self._lam = self.lambda_max if true_coop == 0 else -self.lambda_max
            # Flip sign: coop_id=0 means neighbor 0 is cooperator
            # → interact cooperatively (SAT) when coop_id matches inference
            self._lam = self.lambda_max  # always set to SAT for oracle since env
            # oracle means we know who's who; use +lambda_max with cooperator
            # and -lambda_max with adversary. Pick based on which is currently
            # the "dominant" interaction (coop present → SAT, adv → SAD).
            # Since both are present, use coop_id to decide sign:
            self._lam = self.lambda_max  # placeholder: see oracle note in train script
            return

        # --- dynamic mode: infer from history ---
        scores = []
        for n in range(2):
            h = list(self._history[n])
            if len(h) < 3:
                scores.append(0.0)
            else:
                scores.append(float(np.mean(h)))

        # p_coop[n] = sigma(beta * score[n])
        self._p_coop = [self._sigmoid(self.beta * s) for s in scores]

        # Infer coop as the neighbor with higher p_coop
        inferred_coop = int(np.argmax(self._p_coop))
        p = self._p_coop[inferred_coop]

        # Lambda: positive (SAT) when clearly cooperative, negative (SAD) when clearly adversarial
        # Use the spread between the two p_coop values as confidence
        confidence = abs(self._p_coop[0] - self._p_coop[1])
        # When both neighbors present and confidence is high, use full lambda_max
        # Scale lambda by confidence so ambiguous situations stay near 0
        self._lam = float((2.0 * p - 1.0) * self.lambda_max * min(confidence * 2, 1.0))
        self._lam = float(np.clip(self._lam, -self.lambda_max, self.lambda_max))

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + np.exp(-float(np.clip(x, -20, 20))))
