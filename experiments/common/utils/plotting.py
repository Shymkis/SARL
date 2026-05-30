"""Standard figure generation utilities for SARL experiments."""

import os
import numpy as np


def plot_lambda_sweep(
    lambda_values: list,
    metric_means: list,
    metric_stds: list = None,
    metric_name: str = "goal_rate",
    title: str = None,
    save_path: str = None,
    label: str = None,
    ax=None,
):
    """
    Plot metric vs. lambda with optional error bars.

    Args:
        lambda_values: List of λ values (x-axis).
        metric_means: Mean metric value per λ.
        metric_stds: Std deviation per λ (optional; enables shaded band).
        metric_name: Y-axis label.
        title: Plot title.
        save_path: If set, save figure to this path.
        label: Line label for legend.
        ax: Optional existing matplotlib Axes to plot on.

    Returns:
        (fig, ax) tuple.
    """
    import matplotlib.pyplot as plt
    plt.style.use("seaborn-v0_8-paper")

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure

    x = np.array(lambda_values)
    y = np.array(metric_means)

    ax.plot(x, y, marker='o', linewidth=1.5, label=label)
    if metric_stds is not None:
        std = np.array(metric_stds)
        ax.fill_between(x, y - std, y + std, alpha=0.2)

    ax.set_xlabel("λ (alignment parameter)")
    ax.set_ylabel(metric_name)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    if title:
        ax.set_title(title)
    ax.set_xlim(-1.05, 1.05)
    if label:
        ax.legend()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig, ax


def plot_adaptive_eval_curves(
    episode_indices: list,
    metric_by_lambda: dict,
    metric_name: str = "goal_rate",
    title: str = "Adaptive Adversary Evaluation",
    save_path: str = None,
):
    """
    Plot metric vs. evaluation episode for multiple λ conditions.

    Args:
        episode_indices: List of episode numbers.
        metric_by_lambda: Dict mapping λ label → list of metric values.
        metric_name: Y-axis label.
        title: Plot title.
        save_path: If set, save figure to this path.
    """
    import matplotlib.pyplot as plt
    plt.style.use("seaborn-v0_8-paper")

    fig, ax = plt.subplots(figsize=(8, 4))
    for lam_label, values in metric_by_lambda.items():
        ax.plot(episode_indices, values, label=f"λ={lam_label}", linewidth=1.2)

    ax.set_xlabel("Evaluation episode")
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    ax.legend(ncol=3, fontsize=8)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig, ax
