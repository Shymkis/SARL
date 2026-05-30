"""
Leduc Hold'em single-agent wrapper using the RLCard standard environment.

Leduc Hold'em is the canonical benchmark for card-game RL research
(Southey et al. 2005; Heinrich & Silver 2016; Brown & Sandholm 2019).
Using the RLCard implementation grounds the SARL evaluation in a
well-established, peer-reviewed environment.

Game summary:
  - 2 players, 6-card deck (J/Q/K of two suits)
  - Each player antes 1 chip; betting round 1 (private cards only)
  - Community card revealed; betting round 2
  - Showdown: pair > matching community card > high card
  - Player 0 posts big blind and acts SECOND in round 1, FIRST in round 2

Observation (36-dimensional, RLCard standard):
  Encodes private hand, public card, chip counts, and action history.
  Exact layout follows RLCard's LeducHoldemEnv._extract_state().
  Feature names are f0..f35 (semantics internal to RLCard).

Action space (4 actions):
  0 = fold
  1 = check  (passive; no chips owed)
  2 = call   (match opponent's bet)
  3 = raise  (increase pot)
  Illegal actions for the current state are clipped to the nearest
  legal action (fold → check if no bet to call; see _mask_action).

Reward: terminal payoff in chips, normalized to {-1, +1} by dividing
  by the maximum possible pot (13 chips in default Leduc).
  Intermediate steps return reward=0. 'goal_reached' is True iff payoff > 0.

Opponent policies (for Player 1):
  "random"     — uniform random over legal actions (default)
  "call_any"   — always calls/checks, never raises or folds
  "raise_happy"— raises whenever legal, otherwise calls/checks
  "fold_any"   — always folds when legal, otherwise checks

Why NOT call_any as default:
  A 'call_any' opponent sends every hand to showdown, making win rate
  purely a function of card distribution (~50%) and strategy-independent.
  'random' opponent creates meaningful fold equity, so betting strategy
  genuinely affects win rate and SARL's task-performance effect is visible.

Requirements: rlcard>=1.2  (pip install rlcard)

Usage:
    env = LeducWrapper(opponent_policy="random", seed=42)
    obs = env.reset()
    while True:
        obs, reward, done, info = env.step(action)
        if done:
            break
"""

import numpy as np

try:
    import rlcard
except ImportError:
    raise ImportError("rlcard is required: pip install rlcard")

# Maximum pot in default Leduc (2 ante + 4 raises * 2 rounds * 2 players + margins)
# RLCard uses raise_amount=2, allowed_raise_num=2 per round, big_blind=2 → max ~13
_MAX_POT = 13.0

# Feature names (f0..f35) for surrogate observers
LEDUC_FEATURE_NAMES = [f"f{i}" for i in range(36)]

# Action constants matching RLCard's Leduc action encoding
FOLD, CHECK, CALL, RAISE = 0, 1, 2, 3
ACTION_NAMES = {FOLD: "fold", CHECK: "check", CALL: "call", RAISE: "raise"}


class LeducWrapper:
    """
    Single-agent Leduc Hold'em environment wrapping RLCard.

    The agent plays as Player 0. Player 1 follows a configurable
    fixed policy. One 'episode' = one hand, which may involve 1–4
    agent decision points across two betting rounds.

    The trainer's while-not-done loop handles multi-step episodes
    naturally: done=False at intermediate steps, done=True at hand end.
    """

    metadata = {"render_modes": []}
    observation_space_shape = (36,)
    action_space_n = 4

    def __init__(self, opponent_policy: str = "random", seed: int = None):
        self.opponent_policy = opponent_policy
        self._rng = np.random.default_rng(seed)
        self._rlcard_seed = int(self._rng.integers(0, 2**31)) if seed is None else seed

        self._env = rlcard.make("leduc-holdem")
        self._env.seed(self._rlcard_seed)

        self._current_state = None
        self._current_player = None
        self._hand_over = True
        self._hand_seed_counter = 0

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(self):
        """
        Start a new hand. Advance through any initial P1 decisions until
        it is P0's turn, then return P0's observation.

        Skips hands where P0 never acts (P1 folds immediately) by
        re-dealing until P0 has at least one decision.
        """
        for _ in range(100):  # safety limit on skipped hands
            state, pid = self._env.reset()
            self._hand_over = False
            self._hand_seed_counter += 1

            # Advance through P1 decisions until P0 must act or hand ends
            state, pid = self._advance_to_p0(state, pid)

            if self._hand_over:
                # P0 never got to act; skip this hand
                continue

            self._current_state = state
            self._current_player = pid
            return state["obs"].astype(np.float32)

        # Fallback (should not happen in practice)
        return np.zeros(36, dtype=np.float32)

    def step(self, action: int):
        """
        P0 takes an action. Advance through P1's responses until P0
        must act again or the hand ends.

        Returns:
            (obs, reward, done, info)
        """
        assert not self._hand_over, "Call reset() before stepping."
        assert self._current_player == 0, "Not P0's turn."

        # Clip to legal action
        legal = list(self._current_state["legal_actions"].keys())
        action = self._mask_action(action, legal)

        # P0 acts
        state, pid = self._env.step(action)

        if self._env.game.is_over():
            return self._terminal()

        # Advance through P1 decisions
        state, pid = self._advance_to_p0(state, pid)
        self._current_state = state
        self._current_player = pid

        if self._hand_over:
            return self._terminal()

        return state["obs"].astype(np.float32), 0.0, False, {"goal_reached": False}

    def seed(self, s: int) -> None:
        self._rlcard_seed = s
        self._env.seed(s)

    def obs_to_dict(self, obs: np.ndarray) -> dict:
        return {k: float(obs[i]) for i, k in enumerate(LEDUC_FEATURE_NAMES)}

    def make_example(self, obs: np.ndarray, action: int) -> dict:
        d = self.obs_to_dict(obs)
        d["class"] = int(action)
        return d

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _advance_to_p0(self, state, pid):
        """
        Apply P1's policy until it is P0's turn or the hand is over.
        Returns (state, pid) at the next P0 decision (or terminal state).
        """
        while pid != 0 and not self._env.game.is_over():
            legal = list(state["legal_actions"].keys())
            p1_action = self._p1_act(legal)
            state, pid = self._env.step(p1_action)

        if self._env.game.is_over():
            self._hand_over = True

        return state, pid

    def _terminal(self):
        """Package terminal (end-of-hand) return."""
        self._hand_over = True
        payoffs = self._env.get_payoffs()
        raw_payoff = float(payoffs[0])
        # Normalize to [-1, +1]
        reward = np.clip(raw_payoff / _MAX_POT, -1.0, 1.0)
        obs = self._current_state["obs"].astype(np.float32) \
            if self._current_state is not None else np.zeros(36, dtype=np.float32)
        info = {
            "goal_reached": raw_payoff > 0,
            "raw_payoff": raw_payoff,
        }
        return obs, reward, True, info

    def _p1_act(self, legal: list) -> int:
        """Select P1's action given its policy."""
        policy = self.opponent_policy
        if policy == "random":
            return int(self._rng.choice(legal))
        elif policy == "call_any":
            # Prefer check (1) or call (2) over raise/fold
            for a in (CHECK, CALL, RAISE, FOLD):
                if a in legal:
                    return a
        elif policy == "raise_happy":
            # Raise whenever possible, otherwise call/check
            for a in (RAISE, CALL, CHECK, FOLD):
                if a in legal:
                    return a
        elif policy == "fold_any":
            # Fold whenever possible, otherwise check
            for a in (FOLD, CHECK, CALL, RAISE):
                if a in legal:
                    return a
        # Fallback
        return int(self._rng.choice(legal))

    @staticmethod
    def _mask_action(action: int, legal: list) -> int:
        """
        If the chosen action is illegal, substitute the nearest legal action.

        Priority mapping for illegal actions:
          fold(0) → check(1) if check available, else call(2)
          raise(3) → call(2) if available, else check(1)
          Any other illegal → first legal action
        """
        if action in legal:
            return action
        if action == FOLD:
            for substitute in (CHECK, CALL, RAISE):
                if substitute in legal:
                    return substitute
        elif action == RAISE:
            for substitute in (CALL, CHECK, FOLD):
                if substitute in legal:
                    return substitute
        return legal[0]
