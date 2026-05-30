"""
RARL wrapper for AdversarialGridWorld.

Implements step_rarl(proto_action, adv_action) without modifying Grid_World.py.

Design:
    - Wraps an AGW created with obstacle_probability=0.0 so the internal
      heuristic/adaptive adversary never fires.
    - The adversary DQN's action (0-3: up/down/left/right) is translated to a
      grid position one cell from the current agent position, and placed via
      _try_place_obstacle() before the protagonist step.
    - adv_act_prob controls how often the adversary actually places an obstacle
      (default 0.15 matches the heuristic baseline's obstacle_probability).
      Setting adv_act_prob=1.0 gives an omnipotent adversary that blocks every step.
    - Adversary observes the same 13-feature state as the protagonist.
    - Adversary reward = -protagonist_reward (zero-sum).

Usage:
    from experiments.common.envs.gridworld.Grid_World import AdversarialGridWorld
    raw_env = AdversarialGridWorld(
        grid_size=10,
        max_steps_per_episode=100,
        obstacle_probability=0.0,   # <-- must be 0 for RARL
        adversary_mode="heuristic",
        rendering=False,
    )
    env = RARLGridWorldWrapper(raw_env, adv_act_prob=0.15)

    obs = env.reset()
    obs, proto_reward, adv_reward, done, info = env.step_rarl(proto_action, adv_action)
"""

import random


class RARLGridWorldWrapper:
    """
    Thin wrapper that adds step_rarl() to AdversarialGridWorld.

    The underlying env MUST be created with obstacle_probability=0.0.
    If it is not, the internal adversary will fire independently, making
    the experiment confounded.

    Adversary action space (4 actions):
        0 = place obstacle one cell UP    from agent
        1 = place obstacle one cell DOWN  from agent
        2 = place obstacle one cell LEFT  from agent
        3 = place obstacle one cell RIGHT from agent

    If the chosen cell is invalid (out of bounds, occupied, goal, or agent
    cell), the placement is silently skipped — equivalent to a wasted move.
    adv_act_prob is applied first, so a skipped roll also wastes the action.
    """

    # Adversary uses the same 4 directional actions as the protagonist
    adv_action_space_n: int = 4
    observation_space_shape: tuple = (13,)
    action_space_n: int = 4

    def __init__(self, env, adv_act_prob: float = 0.15):
        """
        Args:
            env:          An AdversarialGridWorld instance with obstacle_probability=0.0.
            adv_act_prob: Probability the adversary's chosen placement is attempted
                          each step. 0.15 matches the heuristic baseline; 1.0 gives
                          an omnipotent adversary (the original broken behaviour).
        """
        self.env = env
        self.adv_act_prob = adv_act_prob
        if getattr(env, "obstacle_probability", 1.0) > 0.0:
            raise ValueError(
                "RARLGridWorldWrapper requires obstacle_probability=0.0 on the "
                "underlying env. Got: {}".format(env.obstacle_probability)
            )

    # ------------------------------------------------------------------
    # Gym-style delegation
    # ------------------------------------------------------------------

    def reset(self):
        return self.env.reset()

    def get_observation(self):
        return self.env.get_observation()

    # ------------------------------------------------------------------
    # RARL interface
    # ------------------------------------------------------------------

    def step_rarl(self, proto_action: int, adv_action: int):
        """
        Execute one RARL step.

        Order of operations:
            1. Adversary places obstacle based on adv_action.
            2. Protagonist takes proto_action.

        Args:
            proto_action: Protagonist action (0=up, 1=down, 2=left, 3=right).
            adv_action:   Adversary action (same encoding — direction from agent).

        Returns:
            (obs, proto_reward, adv_reward, done, info)
        """
        # Step 1: adversary places obstacle (gated by adv_act_prob)
        if random.random() < self.adv_act_prob:
            adv_delta = self.env.action_to_delta[adv_action]
            block_pos = self.env.agent_pos + adv_delta
            self.env._try_place_obstacle(block_pos)

        # Step 2: protagonist moves; internal adversary is silent (prob=0)
        obs, proto_reward, done, info = self.env.step(proto_action)
        adv_reward = -proto_reward  # zero-sum

        return obs, proto_reward, adv_reward, done, info
