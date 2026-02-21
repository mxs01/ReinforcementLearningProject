"""
Edge case tests for replay buffers: base, standard, prioritized, PER, and registry.

Covers boundary conditions not tested in existing test files:
- Buffer size 1
- get_samples with single/duplicate indices
- clear then add
- len exactly at capacity
- sample_batch size == len
- sample batch from overflowed buffer
- PrioritizedReplayBuffer priority index bug, beta clamping, alpha=0
- PERBuffer action_dim int/tuple, seq_length edge cases, danger zone fallback
- Registry edge cases
"""

import numpy as np
import pytest
import torch

from replay_buffer.base import AbstractReplayBuffer
from replay_buffer.standard import ReplayBuffer
from replay_buffer.prioritized import PrioritizedReplayBuffer
from replay_buffer.per import PERBuffer
from replay_buffer.registry import REPLAY_BUFFER_REGISTRY, init_replay_buffer
from configs.replay_buffer import ReplayBufferConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


def _add_n(buf: object, n: int, state_dim: tuple[int, ...] = STATE_DIM, action_dim: tuple[int, ...] = ACTION_DIM) -> None:
    """Helper to add n random experiences."""
    for i in range(n):
        buf.add_experience(
            np.random.randn(*state_dim).astype(np.float32),
            np.random.randn(*action_dim).astype(np.float32),
            float(i),
            np.random.randn(*state_dim).astype(np.float32),
            bool(i % 2),
        )


# ============================================================================
# AbstractReplayBuffer edge cases (via ReplayBuffer)
# ============================================================================


class TestAbstractBufferEdgeCases:
    def test_buffer_size_one(self) -> None:
        buf = ReplayBuffer(buffer_size=1)
        state = np.ones(STATE_DIM, dtype=np.float32)
        buf.add_experience(state, np.zeros(ACTION_DIM), 1.0, state, False)
        assert len(buf) == 1
        assert buf.next_idx == 0  # wraps back to 0

        # Overflow: overwrite the single slot
        state2 = np.ones(STATE_DIM, dtype=np.float32) * 2
        buf.add_experience(state2, np.zeros(ACTION_DIM), 2.0, state2, True)
        assert len(buf) == 1
        # Content should be the latest experience
        s, a, r, ns, d = buf.get_samples([0])
        assert r[0, 0] == pytest.approx(2.0)

    def test_get_samples_single_index(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        _add_n(buf, 3)
        states, actions, rewards, next_states, dones = buf.get_samples([0])
        assert states.shape == (1, STATE_DIM[0])
        assert rewards.shape == (1, 1)

    def test_get_samples_duplicate_indices(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        _add_n(buf, 3)
        states, actions, rewards, next_states, dones = buf.get_samples([0, 0, 0])
        assert states.shape == (3, STATE_DIM[0])
        # All three rows should be identical
        np.testing.assert_array_equal(states[0], states[1])
        np.testing.assert_array_equal(states[0], states[2])

    def test_add_experience_overwrites_oldest(self) -> None:
        buf = ReplayBuffer(buffer_size=3)
        for i in range(3):
            buf.add_experience(np.full(STATE_DIM, i, dtype=np.float32), np.zeros(ACTION_DIM), float(i), np.zeros(STATE_DIM), False)
        # Now add a 4th, which overwrites index 0
        buf.add_experience(np.full(STATE_DIM, 99, dtype=np.float32), np.zeros(ACTION_DIM), 99.0, np.zeros(STATE_DIM), False)
        s, a, r, ns, d = buf.get_samples([0])
        assert r[0, 0] == pytest.approx(99.0)

    def test_clear_then_add(self) -> None:
        buf = ReplayBuffer(buffer_size=5)
        _add_n(buf, 3)
        buf.clear()
        assert len(buf) == 0
        _add_n(buf, 2)
        assert len(buf) == 2
        assert buf.next_idx == 2

    def test_len_exactly_at_capacity(self) -> None:
        buf = ReplayBuffer(buffer_size=5)
        _add_n(buf, 5)
        assert len(buf) == 5


# ============================================================================
# Standard ReplayBuffer edge cases
# ============================================================================


class TestStandardBufferEdgeCases:
    def test_sample_batch_size_equals_len(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        _add_n(buf, 5)
        states, actions, rewards, next_states, dones = buf.sample_batch(5)
        assert states.shape[0] == 5

    def test_sample_batch_size_one(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        _add_n(buf, 5)
        states, actions, rewards, next_states, dones = buf.sample_batch(1)
        assert states.shape == (1, STATE_DIM[0])

    def test_sample_batch_larger_than_len_raises(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        _add_n(buf, 3)
        with pytest.raises(ValueError, match="Not enough"):
            buf.sample_batch(5)

    def test_sample_from_overflowed_buffer(self) -> None:
        """Sampling from a buffer that has wrapped around returns valid (non-None) data."""
        buf = ReplayBuffer(buffer_size=5)
        _add_n(buf, 10)  # overflow twice
        states, actions, rewards, next_states, dones = buf.sample_batch(5)
        assert states.shape == (5, STATE_DIM[0])
        assert not np.any(np.isnan(states))


# ============================================================================
# PrioritizedReplayBuffer edge cases
# ============================================================================


class TestPrioritizedBufferEdgeCases:
    def test_priority_index_after_add(self) -> None:
        """Document the priority index behavior after add_experience.

        add_experience calls super().add_experience() first, which increments
        next_idx, then sets priority at the (already incremented) next_idx.
        This means the priority is set at next_idx AFTER increment, not the
        slot where data was actually written.
        """
        buf = PrioritizedReplayBuffer(buffer_size=10)
        # Before add: next_idx = 0
        _add_n(buf, 1)
        # After add: data written at index 0, next_idx = 1
        # Priority is set at next_idx (1), not at the data index (0)
        assert buf.priorities[1] == buf.max_priority
        # Index 0 (where data actually lives) has priority 0
        assert buf.priorities[0] == 0.0

    def test_beta_clamps_at_one(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=100, beta=0.99, beta_increment=0.1)
        _add_n(buf, 50)
        for _ in range(20):
            buf.sample_batch(8)
        assert buf.beta <= 1.0

    def test_alpha_zero_uniform_sampling(self) -> None:
        """alpha=0 raises all priorities to 0-th power = 1, so sampling is uniform."""
        buf = PrioritizedReplayBuffer(buffer_size=100, alpha_buffer=0.0)
        _add_n(buf, 50)
        # Update priorities to be very different
        buf.update_priorities([0], np.array([1000.0]))
        buf.update_priorities([1], np.array([0.001]))
        # With alpha=0, probabilities should be equal despite different priorities
        samples, idxs, weights = buf.sample_batch(16)
        # Can't verify exact uniformity, but it should not crash
        assert len(idxs) == 16

    def test_update_priorities_zero_td_error(self) -> None:
        """TD error of 0 still results in non-zero priority due to + 1e-6."""
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n(buf, 5)
        buf.update_priorities([0], np.array([0.0]))
        assert buf.priorities[0] == pytest.approx(1e-6, rel=1e-3)

    def test_update_priorities_negative_td_error(self) -> None:
        """Negative TD errors are handled by np.abs()."""
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n(buf, 5)
        buf.update_priorities([0], np.array([-5.0]))
        assert buf.priorities[0] == pytest.approx(5.0 + 1e-6, rel=1e-5)

    def test_sample_from_buffer_size_one(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=1)
        _add_n(buf, 1)
        # The priority was set at index 0 (next_idx after first add wraps to 0
        # for size-1 buffer: (0+1)%1 = 0), so priorities[0] = max_priority
        buf.priorities[0] = buf.max_priority  # ensure non-zero
        samples, idxs, weights = buf.sample_batch(1)
        assert len(idxs) == 1

    def test_clear_then_sample_raises(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n(buf, 5)
        buf.clear()
        with pytest.raises(ValueError, match="Not enough"):
            buf.sample_batch(1)


# ============================================================================
# PERBuffer edge cases
# ============================================================================


class TestPERBufferEdgeCases:
    def test_action_dim_as_int(self) -> None:
        """action_dim passed as int should be converted to tuple."""
        buf = PERBuffer(buffer_size=10, state_dim=STATE_DIM, action_dim=4)
        assert buf.action_dim == (4,)
        assert buf.actions.shape == (10, 4)

    def test_action_dim_as_tuple(self) -> None:
        buf = PERBuffer(buffer_size=10, state_dim=STATE_DIM, action_dim=(4,))
        assert buf.action_dim == (4,)

    def test_seq_length_greater_than_current_size_raises(self) -> None:
        buf = PERBuffer(buffer_size=100, state_dim=STATE_DIM, action_dim=ACTION_DIM, seq_length=5)
        _add_n(buf, 3)
        with pytest.raises(ValueError, match="Not enough"):
            buf.sample_batch(1)

    def test_danger_zone_fallback_uniform(self) -> None:
        """Tiny buffer where entire valid range is danger zone falls back to uniform."""
        # Buffer size 3, seq_length=2 => valid_sampling_range = current_size - 2
        # With 3 experiences: valid_sampling_range = 1, danger zone covers idx 1..2
        # This should trigger the fallback to uniform probabilities
        buf = PERBuffer(buffer_size=3, state_dim=STATE_DIM, action_dim=ACTION_DIM, seq_length=2)
        _add_n(buf, 3)
        # Should not crash; falls back to uniform
        result = buf.sample_batch(1)
        assert result[0].shape[0] == 1

    def test_sample_from_overflowed_buffer(self) -> None:
        """After wrap-around, sampling returns valid data."""
        buf = PERBuffer(buffer_size=10, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n(buf, 20)  # overflow
        assert buf.current_size == 10
        result = buf.sample_batch(5)
        states = result[0]
        assert states.shape == (5, 1, STATE_DIM[0])
        assert not torch.any(torch.isnan(states))

    def test_sample_batch_size_one(self) -> None:
        buf = PERBuffer(buffer_size=50, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n(buf, 10)
        result = buf.sample_batch(1)
        assert result[0].shape[0] == 1

    def test_update_priorities_with_torch_tensor(self) -> None:
        """update_priorities accepts torch.Tensor as td_errors."""
        buf = PERBuffer(buffer_size=50, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n(buf, 10)
        td_errors = torch.tensor([0.5, 1.0, 2.0])
        buf.update_priorities([0, 1, 2], td_errors)
        assert buf.priorities[0] == pytest.approx(0.5 + 1e-6, rel=1e-5)
        assert buf.priorities[2] == pytest.approx(2.0 + 1e-6, rel=1e-5)

    def test_alpha_buffer_zero_uniform(self) -> None:
        """alpha_buffer=0 means all priorities^0=1, so sampling is uniform."""
        buf = PERBuffer(buffer_size=50, state_dim=STATE_DIM, action_dim=ACTION_DIM, alpha_buffer=0.0)
        _add_n(buf, 20)
        buf.update_priorities([0], torch.tensor([1000.0]))
        buf.update_priorities([1], torch.tensor([0.001]))
        result = buf.sample_batch(8)
        assert result[0].shape[0] == 8

    def test_multidim_state(self) -> None:
        """Image-like state dim (3, 10, 10) works correctly."""
        big_state_dim = (3, 10, 10)
        buf = PERBuffer(buffer_size=20, state_dim=big_state_dim, action_dim=ACTION_DIM)
        assert buf.states.shape == (20, 3, 10, 10)
        _add_n(buf, 10, state_dim=big_state_dim)
        result = buf.sample_batch(4)
        states = result[0]
        assert states.shape == (4, 1, 3, 10, 10)

    def test_len_uses_parent_logic(self) -> None:
        """PERBuffer inherits __len__ from AbstractReplayBuffer which checks self.storage.

        PERBuffer does NOT write to self.storage (it uses numpy arrays instead),
        so len() tracks size via the parent's storage list. The parent add_experience
        is NOT called, so storage stays [None]*buffer_size. However, PERBuffer
        also overrides add_experience and updates next_idx, so the parent __len__
        returns next_idx until storage[-1] is not None.

        This documents the behavior: PERBuffer's len() returns next_idx (from parent),
        NOT current_size.
        """
        buf = PERBuffer(buffer_size=5, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n(buf, 3)
        # PERBuffer.add_experience does NOT call super().add_experience(),
        # so self.storage is still [None, None, None, None, None]
        # Parent __len__ returns self.next_idx when storage[-1] is None
        assert len(buf) == buf.next_idx
        assert buf.current_size == 3

    def test_clear_does_not_reset_numpy_arrays(self) -> None:
        """PERBuffer does not override clear(), so parent clear() only resets storage/next_idx.

        This documents the behavior: after clear(), current_size and numpy arrays
        are NOT reset. This is a known inconsistency.
        """
        buf = PERBuffer(buffer_size=5, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n(buf, 3)
        old_current_size = buf.current_size
        buf.clear()
        # Parent clear() resets storage and next_idx to 0
        assert buf.next_idx == 0
        # But PERBuffer's current_size is NOT reset
        assert buf.current_size == old_current_size
        # And numpy arrays still have old data
        assert not np.all(buf.states == 0)


# ============================================================================
# Registry edge cases
# ============================================================================


class TestRegistryEdgeCases:
    def test_base_class_not_in_registry(self) -> None:
        """AbstractReplayBuffer itself should NOT be in the registry."""
        for name, cls in REPLAY_BUFFER_REGISTRY.items():
            assert cls is not AbstractReplayBuffer

    def test_init_standard_ignores_state_action_dim(self) -> None:
        """Standard buffer doesn't need state_dim/action_dim; they should be ignored."""
        cfg = ReplayBufferConfig(buffer_name="standard", buffer_size=50)
        buf = init_replay_buffer(cfg, state_dim=(18,), action_dim=(4,))
        assert isinstance(buf, ReplayBuffer)
        assert buf.buffer_size == 50
