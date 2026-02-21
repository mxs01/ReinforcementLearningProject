"""
Tests for PrioritizedReplayBuffer and PERBuffer.
"""

import numpy as np
import pytest
import torch

from replay_buffer.prioritized import PrioritizedReplayBuffer
from replay_buffer.per import PERBuffer

STATE_DIM = (18,)
ACTION_DIM = (4,)


def _add_n_experiences(
    buffer: PrioritizedReplayBuffer | PERBuffer,
    n: int,
    state_dim: tuple[int, ...] = STATE_DIM,
    action_dim: tuple[int, ...] = ACTION_DIM,
) -> None:
    """Helper to fill a buffer with n random experiences."""
    for _ in range(n):
        state = np.random.randn(*state_dim).astype(np.float32)
        action = np.random.randn(*action_dim).astype(np.float32)
        reward = float(np.random.randn())
        next_state = np.random.randn(*state_dim).astype(np.float32)
        done = bool(np.random.rand() > 0.5)
        buffer.add_experience(state, action, reward, next_state, done)


# ============================================================================
# PrioritizedReplayBuffer
# ============================================================================


class TestPrioritizedReplayBufferInit:
    def test_init_defaults(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=100)
        assert buf.alpha_buffer == 0.6
        assert buf.beta == 0.4
        assert buf.max_priority == 1.0
        assert len(buf.priorities) == 100

    def test_custom_params(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=50, alpha_buffer=0.5, beta=0.3, beta_increment=0.01)
        assert buf.alpha_buffer == 0.5
        assert buf.beta == 0.3


class TestPrioritizedReplayBufferAdd:
    def test_add_sets_max_priority(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n_experiences(buf, 1)
        # The priority at index 0 should be max_priority (initially 1.0)
        # Note: add_experience sets priority at next_idx which is already incremented
        # so priority[1] is set (since next_idx becomes 1 after add), but priority at
        # next_idx is set BEFORE incrementing in parent, then set to max_priority AFTER in child
        assert buf.priorities[1] == buf.max_priority  # next_idx after first add

    def test_len_after_add(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n_experiences(buf, 5)
        assert len(buf) == 5


class TestPrioritizedReplayBufferSample:
    def test_sample_returns_correct_tuple(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=100)
        _add_n_experiences(buf, 50)
        samples, idxs, weights = buf.sample_batch(16)
        states, actions, rewards, next_states, dones = samples
        assert states.shape == (16, STATE_DIM[0])
        assert actions.shape == (16, ACTION_DIM[0])
        assert rewards.shape == (16, 1)
        assert next_states.shape == (16, STATE_DIM[0])
        assert dones.shape == (16, 1)
        assert len(idxs) == 16
        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (16,)

    def test_sample_raises_when_not_enough(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n_experiences(buf, 3)
        with pytest.raises(ValueError, match="Not enough"):
            buf.sample_batch(5)

    def test_beta_increases_on_sample(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=100, beta=0.4, beta_increment=0.1)
        _add_n_experiences(buf, 50)
        initial_beta = buf.beta
        buf.sample_batch(8)
        assert buf.beta > initial_beta
        assert buf.beta <= 1.0

    def test_weights_are_normalized(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=100)
        _add_n_experiences(buf, 50)
        _, _, weights = buf.sample_batch(16)
        assert torch.max(weights).item() <= 1.0 + 1e-6


class TestPrioritizedReplayBufferPriorities:
    def test_update_priorities(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=100)
        _add_n_experiences(buf, 50)
        idxs = [0, 1, 2]
        td_errors = np.array([0.5, 1.0, 2.0])
        buf.update_priorities(idxs, td_errors)
        for idx, td in zip(idxs, td_errors):
            assert buf.priorities[idx] == pytest.approx(abs(td) + 1e-6, rel=1e-5)
        assert buf.max_priority >= max(abs(td_errors)) + 1e-6 - 1e-10

    def test_clear_resets_priorities(self) -> None:
        buf = PrioritizedReplayBuffer(buffer_size=10)
        _add_n_experiences(buf, 5)
        buf.clear()
        assert len(buf) == 0
        assert np.all(buf.priorities == 0)
        assert buf.max_priority == 1.0


# ============================================================================
# PERBuffer
# ============================================================================


class TestPERBufferInit:
    def test_init(self) -> None:
        buf = PERBuffer(buffer_size=100, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        assert buf.current_size == 0
        assert buf.states.shape == (100, STATE_DIM[0])
        assert buf.actions.shape == (100, ACTION_DIM[0])

    def test_init_with_custom_alpha(self) -> None:
        buf = PERBuffer(buffer_size=50, state_dim=STATE_DIM, action_dim=ACTION_DIM, alpha_buffer=0.8)
        assert buf.alpha_buffer == 0.8


class TestPERBufferAdd:
    def test_add_experience(self) -> None:
        buf = PERBuffer(buffer_size=10, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n_experiences(buf, 3)
        assert buf.current_size == 3
        assert buf.next_idx == 3

    def test_add_overflow(self) -> None:
        buf = PERBuffer(buffer_size=5, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n_experiences(buf, 8)
        assert buf.current_size == 5
        assert buf.next_idx == 3  # 8 % 5 = 3


class TestPERBufferSample:
    def test_sample_returns_correct_tensors(self) -> None:
        buf = PERBuffer(buffer_size=100, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n_experiences(buf, 50)
        result = buf.sample_batch(16)
        states, actions, rewards, next_states, dones, idxs = result
        assert isinstance(states, torch.Tensor)
        assert states.shape == (16, 1, STATE_DIM[0])  # seq_length=1
        assert actions.shape == (16, 1, ACTION_DIM[0])
        assert len(idxs) == 16

    def test_sample_raises_when_not_enough(self) -> None:
        buf = PERBuffer(buffer_size=10, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n_experiences(buf, 3)
        with pytest.raises(ValueError, match="Not enough"):
            buf.sample_batch(5)

    def test_sample_with_seq_length(self) -> None:
        buf = PERBuffer(buffer_size=100, state_dim=STATE_DIM, action_dim=ACTION_DIM, seq_length=3)
        _add_n_experiences(buf, 50)
        result = buf.sample_batch(8)
        states = result[0]
        assert states.shape == (8, 3, STATE_DIM[0])  # seq_length=3


class TestPERBufferPriorities:
    def test_update_priorities(self) -> None:
        buf = PERBuffer(buffer_size=100, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n_experiences(buf, 50)
        idxs = [0, 1, 2]
        td_errors = np.array([0.5, 1.0, 2.0])
        buf.update_priorities(idxs, td_errors)
        for idx, td in zip(idxs, td_errors):
            assert buf.priorities[idx] == pytest.approx(abs(td) + 1e-6, rel=1e-5)

    def test_max_priority_updated(self) -> None:
        buf = PERBuffer(buffer_size=100, state_dim=STATE_DIM, action_dim=ACTION_DIM)
        _add_n_experiences(buf, 10)
        buf.update_priorities([0], np.array([100.0]))
        assert buf.max_priority >= 100.0
