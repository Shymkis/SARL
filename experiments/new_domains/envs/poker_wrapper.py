"""
Kuhn Poker single-agent wrapper for SARL training.

Kuhn Poker rules (2-player, 3-card):
  - Deck: Jack (0), Queen (1), King (2). Each player is dealt 1 card.
  - Both players ante 1 chip. Pot starts at 2.
  - Player 0 (the agent) acts first: check (0) or bet (1).
    - If P0 bets:   P1 responds — fold (0) or call (1). Hand ends.
    - If P0 checks: P1 responds — check (0) or bet (1).
      - If P1 checks: showdown. Hand ends.
      - If P1 bets:   P0 responds — fold (0) or call (1). Hand ends.
  - Showdown: higher card wins. King > Queen > Jack.

Agent plays as Player 0. The agent may take 1 or 2 actions per hand,
making this a multi-step episode. The wrapper returns done=False and
reward=0 at intermediate steps; done=True and terminal reward at hand end.

Observation (6-dimensional):
  [0-2] own_card (one-hot):  jack=100, queen=010, king=001
  [3]   p0_has_checked:      1.0 if P0 already checked this hand, else 0.0
  [4]   opp_checked:         1.0 if opponent checked after P0's check, else 0.0
  [5]   opp_bet:             1.0 if opponent bet after P0's check, else 0.0

Action space: {0 = passive (check / fold), 1 = aggressive (bet / call)}
  - On P0's first action: 0=check, 1=bet
  - On P0's second action (only reachable if P0 checked and P1 bet): 0=fold, 1=call

Task reward: +1.0 if agent wins the hand, -1.0 if agent loses.
  'goal_reached' in info is True iff reward > 0.

Surrogate note: Surrogate predicts the agent's action (0 or 1) at each
decision point. Accuracy is exact-match fraction. At λ=-1, a SAD-RL agent
should learn to bluff unpredictably, pushing surrogate accuracy toward 0.5.

Opponent policies:
  "random"      — uniform random over available actions
  "call_any"    — always calls/checks (never folds or bets first)
  "strong_hand" — bets with King, checks with Queen/Jack; calls with King/Queen,
                  folds with Jack when facing a bet
  "always_fold" — always folds when facing a bet (exploitable by aggressive agents)

Usage:
    env = KuhnPokerWrapper(opponent_policy="call_any", seed=42)
    obs = env.reset()
    while True:
        obs, reward, done, info = env.step(action)
        if done:
            break
"""

import numpy as np

# Card constants
JACK, QUEEN, KING = 0, 1, 2
CARD_NAMES = {JACK: "J", QUEEN: "Q", KING: "K"}

# Feature names for surrogate observers
POKER_FEATURE_NAMES = [
    "own_jack", "own_queen", "own_king",
    "p0_has_checked", "opp_checked", "opp_bet",
]


class KuhnPokerWrapper:
    """
    Single-agent Kuhn Poker environment.

    One 'episode' = one hand. The agent may take 1 or 2 actions per hand.
    Intermediate steps return done=False, reward=0.
    Terminal step returns done=True, reward in {-1.0, +1.0}.
    """

    metadata = {"render_modes": []}
    observation_space_shape = (6,)
    action_space_n = 2

    def __init__(self, opponent_policy: str = "call_any", seed: int = None):
        self.opponent_policy = opponent_policy
        self._rng = np.random.default_rng(seed)

        # Hand state (reset each hand)
        self._p0_card: int = -1
        self._p1_card: int = -1
        self._p0_has_checked: bool = False
        self._opp_checked: bool = False
        self._opp_bet: bool = False
        self._hand_over: bool = True

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(self):
        """Deal a new hand. Returns P0's initial observation."""
        deck = [JACK, QUEEN, KING]
        self._rng.shuffle(deck)
        self._p0_card = deck[0]
        self._p1_card = deck[1]
        self._p0_has_checked = False
        self._opp_checked = False
        self._opp_bet = False
        self._hand_over = False
        return self._make_obs()

    def step(self, action: int):
        """
        Agent takes one action in the current hand.

        Args:
            action: 0 = passive (check/fold), 1 = aggressive (bet/call)

        Returns:
            (obs, reward, done, info)
        """
        assert not self._hand_over, "Call reset() before stepping a finished hand."

        if not self._p0_has_checked:
            # P0's first action
            return self._first_action(action)
        else:
            # P0's second action (P1 has bet after P0 checked)
            return self._second_action(action)

    def seed(self, s: int) -> None:
        self._rng = np.random.default_rng(s)

    def obs_to_dict(self, obs: np.ndarray) -> dict:
        return {k: float(obs[i]) for i, k in enumerate(POKER_FEATURE_NAMES)}

    def make_example(self, obs: np.ndarray, action: int) -> dict:
        d = self.obs_to_dict(obs)
        d["class"] = int(action)
        return d

    # ------------------------------------------------------------------
    # Internal: hand logic
    # ------------------------------------------------------------------

    def _first_action(self, action: int):
        """Handle P0's initial check or bet."""
        if action == 1:
            # P0 bets → P1 responds
            p1_action = self._opponent_respond_to_bet()
            if p1_action == 0:
                # P1 folds → P0 wins 1 chip net
                return self._end_hand(winner="p0")
            else:
                # P1 calls → showdown
                return self._end_hand(winner=self._showdown_winner())
        else:
            # P0 checks → P1 acts
            p1_action = self._opponent_act_first()
            if p1_action == 0:
                # P1 checks → showdown
                self._opp_checked = True
                return self._end_hand(winner=self._showdown_winner())
            else:
                # P1 bets → P0 must respond (second action)
                self._p0_has_checked = True
                self._opp_bet = True
                obs = self._make_obs()
                return obs, 0.0, False, {"goal_reached": False}

    def _second_action(self, action: int):
        """Handle P0's fold/call after P1 bet following P0's check."""
        if action == 0:
            # P0 folds → P1 wins 1 chip net
            return self._end_hand(winner="p1")
        else:
            # P0 calls → showdown
            return self._end_hand(winner=self._showdown_winner())

    def _end_hand(self, winner: str):
        self._hand_over = True
        if winner == "p0":
            reward = 1.0
        else:
            reward = -1.0
        obs = self._make_obs()
        info = {
            "goal_reached": reward > 0,
            "p0_card": CARD_NAMES[self._p0_card],
            "p1_card": CARD_NAMES[self._p1_card],
            "winner": winner,
        }
        return obs, reward, True, info

    def _showdown_winner(self) -> str:
        return "p0" if self._p0_card > self._p1_card else "p1"

    # ------------------------------------------------------------------
    # Opponent policies
    # ------------------------------------------------------------------

    def _opponent_act_first(self) -> int:
        """P1 acts after P0 checked. Returns 0=check, 1=bet."""
        policy = self.opponent_policy
        if policy == "random":
            return int(self._rng.integers(0, 2))
        elif policy == "call_any":
            return 0  # always checks (never bets first)
        elif policy == "strong_hand":
            return 1 if self._p1_card == KING else 0
        elif policy == "always_fold":
            return 0  # never bets
        else:
            raise ValueError(f"Unknown opponent_policy: {policy!r}")

    def _opponent_respond_to_bet(self) -> int:
        """P1 responds to P0's bet. Returns 0=fold, 1=call."""
        policy = self.opponent_policy
        if policy == "random":
            return int(self._rng.integers(0, 2))
        elif policy == "call_any":
            return 1  # always calls
        elif policy == "strong_hand":
            # Call with King or Queen; fold with Jack
            return 1 if self._p1_card >= QUEEN else 0
        elif policy == "always_fold":
            return 0  # always folds
        else:
            raise ValueError(f"Unknown opponent_policy: {policy!r}")

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _make_obs(self) -> np.ndarray:
        obs = np.zeros(6, dtype=np.float32)
        if self._p0_card >= 0:
            obs[self._p0_card] = 1.0           # own card one-hot [0-2]
        obs[3] = 1.0 if self._p0_has_checked else 0.0
        obs[4] = 1.0 if self._opp_checked else 0.0
        obs[5] = 1.0 if self._opp_bet else 0.0
        return obs
