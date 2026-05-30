"""
Hanabi-Lite: A simplified cooperative card game inspired by Hanabi.

Captures the core Hanabi dynamic: you can't see your own cards, your
partner gives you hints, and being PREDICTABLE helps your partner
anticipate your plays. This is the canonical SAT-RL environment —
transparency directly improves cooperative outcomes.

Simplifications from full Hanabi:
  - 2 players, 3 colors, 3 ranks (full Hanabi: 2-5 players, 5 colors, 5 ranks)
  - Hand size 3 (full: 4-5)
  - No hint tokens or lives — unlimited hints, 1 life
  - Partner uses a fixed rule-based policy (not learning)

Game rules:
  - Deck of 9 cards (3 colors x 3 ranks)
  - Each player holds 3 cards (can't see own, CAN see partner's)
  - Players alternate turns
  - On your turn: play a card OR hint partner about one card
  - A played card succeeds if it's the next needed rank for that color
  - Successful plays score +1; failed plays end the game
  - Game ends when all 9 cards are successfully played (perfect score)
    or a card is played incorrectly (death)

SARL integration:
  - The SARL agent is Player 0
  - Player 1 is a rule-based partner that plays known-safe cards
  - The surrogate models Player 0's actions
  - SAT-RL: predictable play patterns help the partner give better hints
  - SAD-RL: unpredictable play confuses the partner, hurting coordination

Observation (18-dim):
  [0:9]   partner's visible hand (3 cards x 3 features: color, rank, playable)
  [9:12]  fireworks state (current rank for each of 3 colors)
  [12:15] hints received about own cards (3 cards: known_color_frac)
  [15:17] game state (cards_remaining, score_so_far)
  [17]    turn_number (normalized)

Actions (6):
  0-2: play card from position 0, 1, or 2
  3-5: hint partner about card at position 0, 1, or 2
"""

import numpy as np
from collections import deque

OBS_DIM = 18
ACTION_DIM = 6
N_COLORS = 3
N_RANKS = 3
HAND_SIZE = 3


class Card:
    def __init__(self, color, rank):
        self.color = color  # 0, 1, 2
        self.rank = rank    # 0, 1, 2 (represents 1, 2, 3)

    def __repr__(self):
        colors = ['R', 'G', 'B']
        return f"{colors[self.color]}{self.rank+1}"


class RuleBasedPartner:
    """Simple partner that plays known-safe cards or hints randomly."""

    def __init__(self, rng):
        self._rng = rng

    def select_action(self, own_hand, fireworks, hints_about_own, agent_hand):
        """
        Play a known-safe card if possible, otherwise hint the agent.
        """
        # Check if any card in hand is playable and we know about it
        for i, card in enumerate(own_hand):
            if card is not None and fireworks[card.color] == card.rank:
                # This card is the next needed for its color
                if hints_about_own[i] > 0.3:  # we have some info
                    return i  # play it (action 0-2)

        # Otherwise, hint the agent about a playable card
        for i, card in enumerate(agent_hand):
            if card is not None and fireworks[card.color] == card.rank:
                return 3 + i  # hint about agent's card i

        # Random hint if nothing obvious
        return 3 + int(self._rng.integers(0, HAND_SIZE))


class HanabiLiteEnv:
    """
    Hanabi-Lite cooperative card game.

    Parameters
    ----------
    max_turns : int
        Maximum turns before timeout.
    seed : int or None
    """

    metadata = {"render_modes": []}
    observation_space_shape = (OBS_DIM,)
    action_space_n = ACTION_DIM

    def __init__(self, max_turns=30, seed=None):
        self.max_turns = max_turns
        self._rng = np.random.default_rng(seed)
        self._partner = RuleBasedPartner(self._rng)

        # Game state
        self.deck = []
        self.hands = [[], []]  # [agent_hand, partner_hand]
        self.fireworks = [0, 0, 0]  # next needed rank per color
        self.score = 0
        self.turn = 0
        self.hints_about_agent = [0.0, 0.0, 0.0]  # how much agent knows about own cards
        self.hints_about_partner = [0.0, 0.0, 0.0]
        self.game_over = False
        self.agent_turn = True

    def reset(self):
        # Create and shuffle deck
        self.deck = []
        for c in range(N_COLORS):
            for r in range(N_RANKS):
                self.deck.append(Card(c, r))
        self._rng.shuffle(self.deck)

        # Deal hands
        self.hands = [[], []]
        for _ in range(HAND_SIZE):
            self.hands[0].append(self.deck.pop() if self.deck else None)
            self.hands[1].append(self.deck.pop() if self.deck else None)

        self.fireworks = [0, 0, 0]
        self.score = 0
        self.turn = 0
        self.hints_about_agent = [0.0, 0.0, 0.0]
        self.hints_about_partner = [0.0, 0.0, 0.0]
        self.game_over = False
        self.agent_turn = True

        return self._get_obs()

    def step(self, action):
        """Agent takes an action, then partner takes an action."""
        assert 0 <= action < ACTION_DIM
        self.turn += 1

        reward = 0.0
        info = {"goal_reached": False}

        # Agent's turn
        if action < 3:
            # Play card from position
            reward += self._play_card(0, action)
        else:
            # Hint partner about their card
            hint_pos = action - 3
            if hint_pos < len(self.hands[1]) and self.hands[1][hint_pos] is not None:
                self.hints_about_partner[hint_pos] = min(1.0, self.hints_about_partner[hint_pos] + 0.5)

        if self.game_over:
            info["goal_reached"] = self.score >= N_COLORS * N_RANKS
            info["score"] = self.score
            info["max_score"] = N_COLORS * N_RANKS
            info["turn"] = self.turn
            return self._get_obs(), reward, True, info

        # Partner's turn
        partner_action = self._partner.select_action(
            self.hands[1], self.fireworks, self.hints_about_partner, self.hands[0]
        )
        if partner_action < 3:
            reward += self._play_card(1, partner_action)
        else:
            hint_pos = partner_action - 3
            if hint_pos < len(self.hands[0]) and self.hands[0][hint_pos] is not None:
                self.hints_about_agent[hint_pos] = min(1.0, self.hints_about_agent[hint_pos] + 0.5)

        # Check end conditions
        timeout = self.turn >= self.max_turns
        perfect = self.score >= N_COLORS * N_RANKS
        done = self.game_over or timeout or perfect

        if perfect:
            reward += 1.0
        elif timeout:
            reward += -0.5

        info["goal_reached"] = perfect
        info["score"] = self.score
        info["max_score"] = N_COLORS * N_RANKS
        info["turn"] = self.turn

        return self._get_obs(), reward, done, info

    def _play_card(self, player, position):
        """Play a card. Returns reward (+1 success, -1 failure ending game)."""
        if position >= len(self.hands[player]) or self.hands[player][position] is None:
            return 0.0

        card = self.hands[player][position]

        if self.fireworks[card.color] == card.rank:
            # Success! Card is the next needed rank
            self.fireworks[card.color] += 1
            self.score += 1
            reward = 0.5
        else:
            # Failure! Wrong card
            self.game_over = True
            reward = -1.0

        # Replace card from deck
        if self.deck:
            self.hands[player][position] = self.deck.pop()
            # Reset hints for the new card
            if player == 0:
                self.hints_about_agent[position] = 0.0
            else:
                self.hints_about_partner[position] = 0.0
        else:
            self.hands[player][position] = None

        return reward

    def _get_obs(self):
        """Agent's observation: sees partner's hand, fireworks, hints about own cards."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)

        # Partner's hand (agent CAN see this)
        for i in range(HAND_SIZE):
            if i < len(self.hands[1]) and self.hands[1][i] is not None:
                card = self.hands[1][i]
                obs[i * 3] = card.color / (N_COLORS - 1) * 2 - 1      # color normalized
                obs[i * 3 + 1] = card.rank / (N_RANKS - 1) * 2 - 1    # rank normalized
                # Is this card playable?
                obs[i * 3 + 2] = 1.0 if self.fireworks[card.color] == card.rank else -1.0

        # Fireworks state
        for c in range(N_COLORS):
            obs[9 + c] = self.fireworks[c] / N_RANKS * 2 - 1

        # Hints about own cards
        for i in range(HAND_SIZE):
            obs[12 + i] = self.hints_about_agent[i] * 2 - 1

        # Game state
        obs[15] = len(self.deck) / (N_COLORS * N_RANKS) * 2 - 1  # cards remaining
        obs[16] = self.score / (N_COLORS * N_RANKS) * 2 - 1       # score progress

        # Turn
        obs[17] = self.turn / self.max_turns * 2 - 1

        return obs


# Feature names for surrogate
FEATURE_NAMES = [
    "partner_card0_color", "partner_card0_rank", "partner_card0_playable",
    "partner_card1_color", "partner_card1_rank", "partner_card1_playable",
    "partner_card2_color", "partner_card2_rank", "partner_card2_playable",
    "fireworks_0", "fireworks_1", "fireworks_2",
    "hint_own_0", "hint_own_1", "hint_own_2",
    "cards_remaining", "score_progress", "turn_progress",
]
