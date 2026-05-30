"""
MORL Scalarization Baseline.

Implements a linear-scalarized multi-objective RL reward:

    R_MORL = (1 - w) * P + w * H_norm(pi)

where:
    P          = task performance signal (from environment)
    H_norm(pi) = Shannon entropy of action distribution, normalized to [0, 1]
    w          = scalarization weight in [0, 1]

This is the "handcrafted unpredictability" baseline. Unlike SARL, which
derives its second objective endogenously from a learned surrogate, MORL
uses a fixed entropy objective. The comparison tests whether surrogate-
mediated pressure produces qualitatively different behavior from entropy
maximization.

Reference:
    Hayes et al. 2022, "A practical guide to multi-objective RL and planning"
    Felten et al. 2023, MO-Gymnasium / MORL-Baselines toolkit
"""

import numpy as np
import torch
import torch.nn.functional as F


def policy_entropy(agent, obs: np.ndarray, temperature: float = 1.0) -> float:
    """
    Compute normalized Shannon entropy of the DQN's softmax action distribution.

    Args:
        agent: DQNAgent with a policy_net attribute.
        obs: Observation array.
        temperature: Softmax temperature (higher = softer distribution).

    Returns:
        Entropy in [0, 1], where 1 = uniform random and 0 = deterministic.
    """
    obs_t = torch.FloatTensor(np.array(obs, dtype=np.float32)).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        q_values = agent.policy_net(obs_t)
        probs = F.softmax(q_values / temperature, dim=-1).squeeze(0)
        # Clamp to avoid log(0)
        probs = probs.clamp(min=1e-8)
        entropy = -(probs * probs.log()).sum().item()

    n_actions = q_values.shape[-1]
    max_entropy = np.log(n_actions)
    if max_entropy == 0:
        return 0.0
    return entropy / max_entropy


def morl_reward(
    task_perf: float,
    entropy_norm: float,
    weight: float,
) -> float:
    """
    Compute the MORL scalarized reward (symmetric formulation).

    R_MORL = (1 - |w|) * P + w * H_norm

    Positive w maximizes entropy (SAD-like unpredictability).
    Negative w minimizes entropy (SAT-like determinism).
    At |w|=1, task reward vanishes — matching SARL's behavior at |lambda|=1.

    Args:
        task_perf:    Task performance P (same scale as SARL, typically in [-1, +1]).
        entropy_norm: Normalized policy entropy in [0, 1].
        weight:       Scalarization weight w in [-1, 1].

    Returns:
        Scalar MORL reward.
    """
    return (1.0 - abs(weight)) * task_perf + weight * entropy_norm
