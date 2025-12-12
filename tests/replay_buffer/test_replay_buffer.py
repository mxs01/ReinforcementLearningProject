"""
@fileoverview: Test cases to ensure that the Replay Buffer works as expected.
"""

import numpy as np
import pytest
from replay_buffer.standard import ReplayBuffer


def test_replay_buffer_negative_buffer_size() -> None:
    with pytest.raises(AssertionError):
        ReplayBuffer(buffer_size=-5)


def test_replay_buffer_add() -> None:
    buffer = ReplayBuffer(buffer_size=5)
    state = np.zeros((3, 10, 10))
    action = np.zeros((3))
    reward = 10
    next_state = np.ones((3, 10, 10))
    done = False
    buffer.add_experience(state=state, action=action, reward=reward, next_state=next_state, done=done)
    assert len(buffer) == 1, f"Buffer length should be 1 after adding one experience, got {len(buffer)}"
    assert buffer.storage[0] == (
        state,
        action,
        reward,
        next_state,
        done,
    ), f"Stored experience does not match the added experience. Expected {(state, action, reward, next_state, done)}, got {buffer.storage[0]}"
    assert buffer.next_idx == 1, f"Next index should be 1 after adding one experience, got {buffer.next_idx}"


def test_replay_buffer_overflow() -> None:
    buffer = ReplayBuffer(buffer_size=5)
    state = np.zeros((3, 10, 10))
    action = np.zeros((3))
    reward = 10
    next_state = np.ones((3, 10, 10))
    done = False

    buffer.add_experience(state=state, action=action, reward=reward, next_state=next_state, done=True)
    for _ in range(7):
        buffer.add_experience(state=state, action=action, reward=reward, next_state=next_state, done=done)
    assert len(buffer) == 5
    assert buffer.next_idx == 3, f"Next index should wrap around after reaching buffer size. Expected 3, got {buffer.next_idx}"
    assert buffer.storage[0] != (state, action, reward, next_state, True), "Oldest experience was not overwritten correctly."


def test_replay_buffer_samples() -> None:
    buffer = ReplayBuffer(buffer_size=10)
    state = np.zeros((3, 10, 10))
    action = np.zeros((3))
    reward = 10
    next_state = np.ones((3, 10, 10))
    done = False

    for _ in range(5):
        buffer.add_experience(state=state, action=action, reward=reward, next_state=next_state, done=done)

    batch_size = 3
    states, actions, rewards, next_states, dones = buffer.sample_batch(batch_size=batch_size)

    assert states.shape == (batch_size, 3, 10, 10), f"Expected states shape {(batch_size, 3, 10, 10)}, got {states.shape}"
    assert actions.shape == (batch_size, 3), f"Expected actions shape {(batch_size, 3)}, got {actions.shape}"
    assert rewards.shape == (batch_size, 1), f"Expected rewards shape {(batch_size, 1)}, got {rewards.shape}"
    assert next_states.shape == (batch_size, 3, 10, 10), f"Expected next_states shape {(batch_size, 3, 10, 10)}, got {next_states.shape}"
    assert dones.shape == (batch_size, 1), f"Expected dones shape {(batch_size, 1)}, got {dones.shape}"
