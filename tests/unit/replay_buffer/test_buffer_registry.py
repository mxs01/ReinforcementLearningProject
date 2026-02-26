"""
Tests for AbstractReplayBuffer base class and the buffer registry.
"""

import numpy as np
import pytest

from replay_buffer.base import AbstractReplayBuffer
from replay_buffer.standard import ReplayBuffer
from replay_buffer.registry import REPLAY_BUFFERS, init_replay_buffer
from configs.replay_buffer import ReplayBufferConfig

STATE_DIM = (18,)
ACTION_DIM = (4,)


# ============================================================================
# AbstractReplayBuffer (tested via ReplayBuffer)
# ============================================================================


class TestAbstractReplayBuffer:
    def test_negative_buffer_size_raises(self) -> None:
        with pytest.raises(AssertionError):
            ReplayBuffer(buffer_size=-1)

    def test_zero_buffer_size_raises(self) -> None:
        with pytest.raises(AssertionError):
            ReplayBuffer(buffer_size=0)

    def test_len_empty(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        assert len(buf) == 0

    def test_len_after_adds(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        for _ in range(5):
            buf.add_experience(np.zeros(STATE_DIM), np.zeros(ACTION_DIM), 0.0, np.zeros(STATE_DIM), False)
        assert len(buf) == 5

    def test_len_after_overflow(self) -> None:
        buf = ReplayBuffer(buffer_size=5)
        for _ in range(8):
            buf.add_experience(np.zeros(STATE_DIM), np.zeros(ACTION_DIM), 0.0, np.zeros(STATE_DIM), False)
        assert len(buf) == 5

    def test_next_idx_wraps(self) -> None:
        buf = ReplayBuffer(buffer_size=3)
        for _ in range(5):
            buf.add_experience(np.zeros(STATE_DIM), np.zeros(ACTION_DIM), 0.0, np.zeros(STATE_DIM), False)
        assert buf.next_idx == 2  # 5 % 3 = 2

    def test_get_samples_correct_shapes(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        for _ in range(5):
            buf.add_experience(np.random.randn(*STATE_DIM), np.random.randn(*ACTION_DIM), 1.0, np.random.randn(*STATE_DIM), False)
        states, actions, rewards, next_states, dones = buf.get_samples([0, 1, 2])
        assert states.shape == (3, STATE_DIM[0])
        assert actions.shape == (3, ACTION_DIM[0])
        assert rewards.shape == (3, 1)
        assert next_states.shape == (3, STATE_DIM[0])
        assert dones.shape == (3, 1)

    def test_repr(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        r = repr(buf)
        assert "ReplayBuffer" in r
        assert "buffer_size=10" in r

    def test_str(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        s = str(buf)
        assert "10" in s

    def test_clear(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        for _ in range(5):
            buf.add_experience(np.zeros(STATE_DIM), np.zeros(ACTION_DIM), 0.0, np.zeros(STATE_DIM), False)
        buf.clear()
        assert len(buf) == 0
        assert buf.next_idx == 0

    def test_sample_batch_raises_when_empty(self) -> None:
        buf = ReplayBuffer(buffer_size=10)
        with pytest.raises(ValueError):
            buf.sample_batch(5)


# ============================================================================
# Replay Buffer Registry
# ============================================================================


class TestBufferRegistry:
    def test_registry_not_empty(self) -> None:
        assert len(REPLAY_BUFFERS) > 0

    def test_registry_contains_standard(self) -> None:
        assert "STANDARD" in REPLAY_BUFFERS

    def test_registry_values_are_buffer_subclasses(self) -> None:
        for name, cls in REPLAY_BUFFERS.items():
            assert issubclass(cls, AbstractReplayBuffer), f"{name} is not a subclass of AbstractReplayBuffer"

    def test_registry_available_returns_sorted_list(self) -> None:
        available = REPLAY_BUFFERS.available()
        assert isinstance(available, list)
        assert available == sorted(available)
        assert "STANDARD" in available

    def test_registry_getitem(self) -> None:
        cls = REPLAY_BUFFERS["STANDARD"]
        assert cls is ReplayBuffer

    def test_registry_getitem_unknown_raises_keyerror(self) -> None:
        with pytest.raises(KeyError, match="not registered"):
            _ = REPLAY_BUFFERS["NONEXISTENT"]

    def test_registry_get_returns_none_for_unknown(self) -> None:
        result = REPLAY_BUFFERS.get("NONEXISTENT")
        assert result is None

    def test_registry_repr(self) -> None:
        r = repr(REPLAY_BUFFERS)
        assert "Registry" in r
        assert "replay_buffers" in r


class TestInitReplayBuffer:
    def test_init_standard(self) -> None:
        cfg = ReplayBufferConfig(buffer_name="standard", buffer_size=100)
        buf = init_replay_buffer(cfg)
        assert isinstance(buf, ReplayBuffer)
        assert buf.buffer_size == 100

    def test_init_unknown_raises(self) -> None:
        cfg = ReplayBufferConfig(buffer_name="nonexistent", buffer_size=100)
        with pytest.raises(ValueError, match="not recognized"):
            init_replay_buffer(cfg)

    def test_init_case_insensitive(self) -> None:
        cfg = ReplayBufferConfig(buffer_name="Standard", buffer_size=100)
        buf = init_replay_buffer(cfg)
        assert isinstance(buf, ReplayBuffer)
