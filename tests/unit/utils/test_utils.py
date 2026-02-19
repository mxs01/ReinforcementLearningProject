"""
Tests for utility functions: RunningRewardNormalizer and compute_running_mean.
"""

import numpy as np
import torch

from utils.utils import RunningRewardNormalizer, compute_running_mean


class TestComputeRunningMean:
    def test_window_larger_than_array(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0])
        result = compute_running_mean(rewards, window_size=5)
        assert np.isclose(result, 2.0)

    def test_exact_window(self) -> None:
        rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = compute_running_mean(rewards, window_size=3)
        # Window means: [2, 3, 4]
        expected = np.array([2.0, 3.0, 4.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_single_element(self) -> None:
        rewards = np.array([5.0])
        result = compute_running_mean(rewards, window_size=3)
        assert np.isclose(result, 5.0)

    def test_constant_rewards(self) -> None:
        rewards = np.full(10, 3.0)
        result = compute_running_mean(rewards, window_size=4)
        np.testing.assert_array_almost_equal(result, np.full(7, 3.0))


class TestRunningRewardNormalizer:
    def test_initial_state(self) -> None:
        norm = RunningRewardNormalizer()
        assert norm._mean == 0.0
        assert norm._var == 1.0
        assert norm._count == 0

    def test_normalize_updates_stats(self) -> None:
        norm = RunningRewardNormalizer()
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        norm.normalize(rewards)
        assert norm._count == 5
        assert norm._mean != 0.0

    def test_normalize_returns_correct_shape(self) -> None:
        norm = RunningRewardNormalizer()
        rewards = torch.randn(32, 1)
        result = norm.normalize(rewards)
        assert result.shape == (32, 1)

    def test_normalize_zero_mean_unit_variance_after_many_batches(self) -> None:
        """After many batches of the same distribution, normalized rewards
        should be approximately zero-mean."""
        norm = RunningRewardNormalizer()
        # Feed many batches to stabilize statistics
        for _ in range(100):
            rewards = torch.randn(64, 1) * 5.0 + 10.0  # mean=10, std=5
            normalized = norm.normalize(rewards)
        # The last batch's normalized mean should be approximately 0
        assert abs(normalized.mean().item()) < 1.0

    def test_normalize_preserves_relative_order(self) -> None:
        """Normalization should preserve the relative order of rewards."""
        norm = RunningRewardNormalizer()
        # First pass to establish stats
        norm.normalize(torch.randn(100, 1))
        # Second pass
        rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
        normalized = norm.normalize(rewards)
        # Should be monotonically increasing
        for i in range(len(normalized) - 1):
            assert normalized[i] < normalized[i + 1]

    def test_custom_epsilon(self) -> None:
        norm = RunningRewardNormalizer(epsilon=1e-4)
        assert norm._epsilon == 1e-4
