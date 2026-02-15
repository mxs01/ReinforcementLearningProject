"""
@fileoverview Running observation normalizer using Welford's online algorithm.

Maintains per-dimension running mean and variance for observation normalization.
Unlike reward normalization, observation normalization is safe for off-policy
replay because the statistics change slowly (millions of samples) and the
normalized values are computed at read-time, not stored in the buffer.
"""

import numpy as np


class RunningMeanStd:
    """Welford online running mean/variance tracker (per dimension).

    Tracks element-wise mean and variance over a stream of vectors.
    Used to normalize observations to approximately zero mean and unit variance.

    Args:
        shape: Shape of each observation vector (e.g., (18,) for Hockey).
        epsilon: Small constant for numerical stability in division.
        clip: Clip normalized observations to [-clip, +clip].
    """

    def __init__(self, shape: tuple, epsilon: float = 1e-8, clip: float = 5.0) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0
        self.epsilon = epsilon
        self.clip = clip

    def update(self, x: np.ndarray) -> None:
        """Update running statistics with a single observation or batch.

        Args:
            x: Observation array. Shape (obs_dim,) for single obs,
               or (batch_size, obs_dim) for a batch.
        """
        if x.ndim == 1:
            x = x[np.newaxis, :]  # (1, obs_dim)

        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        """Parallel Welford update from precomputed batch moments."""
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / max(total_count, 1)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / max(total_count, 1)
        new_var = m2 / max(total_count, 1)

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize observation(s) using current running statistics.

        Args:
            x: Observation array. Shape (obs_dim,) or (batch_size, obs_dim).

        Returns:
            Normalized and clipped observation(s), same shape as input.
        """
        std = np.sqrt(self.var + self.epsilon)
        normalized = (x - self.mean) / std
        return np.clip(normalized, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        """Return serializable state for checkpointing."""
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": self.count,
            "epsilon": self.epsilon,
            "clip": self.clip,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore state from a checkpoint dict."""
        self.mean = state["mean"].copy()
        self.var = state["var"].copy()
        self.count = state["count"]
        self.epsilon = state.get("epsilon", 1e-8)
        self.clip = state.get("clip", 5.0)
