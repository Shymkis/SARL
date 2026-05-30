"""
Rock-Paper-Scissors single-agent gymnasium wrapper (PettingZoo backend).

Wraps PettingZoo's rps_v2 environment into a single-agent interface suitable
for the SARL training loop. The agent plays as player_0 against a configurable
opponent policy.

Action space: {0=Rock, 1=Paper, 2=Scissors}
Observation: flat array of [my_last_action (one-hot 3), opponent_last_action (one-hot 3)]
              → 6-dimensional. On the first step, both are [0,0,0] (no prior action).

Task reward: +1 for win, -1 for loss, 0 for draw (per round).

Surrogate note: For RPS, the action space is {0,1,2}. Surrogate accuracy uses
exact-match (ε=0). A SAD-RL agent at λ=-1 should approach surrogate accuracy
≈ 1/3 (chance level) as it learns a near-uniform mixed strategy.

Usage:
    env = RPSWrapper(opponent_policy="random")
    obs = env.reset()
    obs, reward, done, info = env.step(action)

Opponent policies:
    "random"  — uniform random (default)
    "rock"    — always plays Rock
    "paper"   — always plays Paper
    "scissors"— always plays Scissors
    "counter" — plays the action that beats the agent's last action (exploits SAT agents)
"""

import numpy as np


# RPS feature names for surrogate observers
RPS_FEATURE_NAMES = [
    "my_last_rock", "my_last_paper", "my_last_scissors",
    "opp_last_rock", "opp_last_paper", "opp_last_scissors",
]

# Action indices
ROCK, PAPER, SCISSORS = 0, 1, 2

# Win table: WINS[a] is the action that a beats
BEATS = {PAPER: ROCK, SCISSORS: PAPER, ROCK: SCISSORS}  # BEATS[a] = action beaten by a
LOSES_TO = {ROCK: PAPER, PAPER: SCISSORS, SCISSORS: ROCK}  # LOSES_TO[a] = action that beats a


class RPSWrapper:
    """
    Single-agent RPS environment.

    Internally manages round-by-round play. One 'episode' consists of a single
    round (one action → reward). done=True after every step (episodic).

    To play a sequence of rounds, call reset() + step() repeatedly.
    """

    metadata = {"render_modes": []}
    observation_space_shape = (6,)
    action_space_n = 3

    def __init__(self, opponent_policy: str = "random", seed: int = None):
        self.opponent_policy = opponent_policy
        self._rng = np.random.default_rng(seed)
        self._my_last_action: int = -1
        self._opp_last_action: int = -1
        self._episode_count: int = 0

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(self):
        """
        Reset for the next round.

        Intentionally does NOT clear _my_last_action/_opp_last_action so that
        the counter opponent can see the agent's previous action and the agent's
        observation carries prior-round context. Only __init__ sets these to -1
        (the true game-start state).
        """
        return self._make_obs()

    def step(self, action: int):
        """
        Play one round.

        Args:
            action: Agent's action {0=Rock, 1=Paper, 2=Scissors}.

        Returns:
            (obs, reward, done, info)
            obs: 6-dim float array
            reward: +1 win / -1 loss / 0 draw
            done: always True (episodic rounds)
            info: {'goal_reached': reward > 0, 'win': ..., 'draw': ..., 'opp_action': ...}
        """
        opp_action = self._opponent_act()
        reward = self._compute_reward(action, opp_action)

        self._my_last_action = action
        self._opp_last_action = opp_action
        self._episode_count += 1

        obs = self._make_obs()
        info = {
            "goal_reached": reward > 0,
            "win": reward > 0,
            "draw": reward == 0,
            "opp_action": opp_action,
        }
        return obs, float(reward), True, info  # done=True always

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def obs_to_dict(self, obs: np.ndarray) -> dict:
        """Convert obs array to feature dict for surrogate observers."""
        return {k: float(obs[i]) for i, k in enumerate(RPS_FEATURE_NAMES)}

    def make_example(self, obs: np.ndarray, action: int) -> dict:
        d = self.obs_to_dict(obs)
        d["class"] = int(action)
        return d

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_obs(self) -> np.ndarray:
        obs = np.zeros(6, dtype=np.float32)
        if self._my_last_action >= 0:
            obs[self._my_last_action] = 1.0
        if self._opp_last_action >= 0:
            obs[3 + self._opp_last_action] = 1.0
        return obs

    def _opponent_act(self) -> int:
        policy = self.opponent_policy
        if policy == "random":
            return int(self._rng.integers(0, 3))
        elif policy == "rock":
            return ROCK
        elif policy == "paper":
            return PAPER
        elif policy == "scissors":
            return SCISSORS
        elif policy == "counter":
            if self._my_last_action < 0:
                return int(self._rng.integers(0, 3))
            return LOSES_TO[self._my_last_action]
        else:
            raise ValueError(f"Unknown opponent_policy: {policy!r}")

    @staticmethod
    def _compute_reward(my_action: int, opp_action: int) -> int:
        if my_action == opp_action:
            return 0
        if BEATS.get(my_action) == opp_action:
            return 1
        return -1
