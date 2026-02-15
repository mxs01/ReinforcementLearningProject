"""
@fileoverview Utility functions for reinforcement learning project.
"""

import numpy as np
import torch


def compute_running_mean(rewards: np.ndarray, window_size: int) -> np.ndarray:
    """Running mean implementation

    Args:
            x (np.ndarray): rewards array
            window_size (int): window size

    Returns:
            np.ndarray: running mean array
    """
    if len(rewards) < window_size:
        return np.array(np.mean(rewards))
    cumsum = np.cumsum(np.insert(rewards, 0, 0))
    return (cumsum[window_size:] - cumsum[:-window_size]) / float(window_size)


class RunningRewardNormalizer:
    """Welford online running mean/variance normalizer for reward signals.

    Normalizes rewards to zero mean and unit variance using an exponentially
    stable running estimate. This prevents reward-scale-driven Q-value
    explosion/collapse in off-policy RL.

    Usage:
        normalizer = RunningRewardNormalizer()
        normalized_rewards = normalizer.normalize(rewards_tensor)
    """

    def __init__(self, epsilon: float = 1e-8) -> None:
        self._mean: float = 0.0
        self._var: float = 1.0
        self._count: int = 0
        self._epsilon = epsilon

    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        """Update running statistics and return normalized rewards.

        Args:
            rewards (torch.Tensor): Raw reward tensor from the batch.

        Returns:
            torch.Tensor: Normalized rewards (zero mean, unit variance).
        """
        batch = rewards.detach().cpu().numpy().flatten()
        batch_mean = float(np.mean(batch))
        batch_var = float(np.var(batch))
        batch_count = len(batch)

        # Welford parallel update
        new_count = self._count + batch_count
        delta = batch_mean - self._mean
        new_mean = self._mean + delta * batch_count / max(new_count, 1)
        m_a = self._var * self._count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self._count * batch_count / max(new_count, 1)
        new_var = m2 / max(new_count, 1)

        self._mean = new_mean
        self._var = new_var
        self._count = new_count

        std = (self._var ** 0.5) + self._epsilon
        return (rewards - self._mean) / std
