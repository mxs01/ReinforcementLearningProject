"""
Tests for BasicOpponentWrapper.

The underlying BasicOpponent from HockeyEnv is mocked so these are pure unit tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

STATE_DIM = (18,)
ACTION_DIM = (4,)

_BOW_MOD = "opponents.basic_opponent_wrapper"


@pytest.fixture()
def weak_wrapper() -> object:
    """Create a weak BasicOpponentWrapper with BasicOpponent mocked."""
    with patch(f"{_BOW_MOD}.BasicOpponent") as mock_cls:
        mock_cls.return_value = MagicMock()
        from opponents.basic_opponent_wrapper import BasicOpponentWrapper

        yield BasicOpponentWrapper(weak=True, name="weak")


@pytest.fixture()
def strong_wrapper() -> object:
    """Create a strong BasicOpponentWrapper with BasicOpponent mocked."""
    with patch(f"{_BOW_MOD}.BasicOpponent") as mock_cls:
        mock_cls.return_value = MagicMock()
        from opponents.basic_opponent_wrapper import BasicOpponentWrapper

        yield BasicOpponentWrapper(weak=False, name="strong")


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


class TestBasicOpponentWrapperInit:
    """Verify construction for weak and strong variants."""

    def test_weak_creates_correct_attributes(self, weak_wrapper: object) -> None:
        """weak=True should set name='weak', correct dims."""
        assert weak_wrapper._name == "weak"
        assert weak_wrapper._weak is True
        assert weak_wrapper.state_dim == STATE_DIM
        assert weak_wrapper.action_dim == ACTION_DIM

    def test_strong_creates_correct_attributes(self, strong_wrapper: object) -> None:
        """weak=False should set name='strong', correct dims."""
        assert strong_wrapper._name == "strong"
        assert strong_wrapper._weak is False
        assert strong_wrapper.state_dim == STATE_DIM
        assert strong_wrapper.action_dim == ACTION_DIM

    @patch(f"{_BOW_MOD}.BasicOpponent")
    def test_basic_opponent_created_with_weak_flag(self, mock_basic_opponent_cls: object) -> None:
        """BasicOpponent should be instantiated with the given weak flag."""
        from opponents.basic_opponent_wrapper import BasicOpponentWrapper

        BasicOpponentWrapper(weak=True, name="weak")
        mock_basic_opponent_cls.assert_called_once_with(weak=True)

    @patch(f"{_BOW_MOD}.BasicOpponent")
    def test_basic_opponent_created_with_strong_flag(self, mock_basic_opponent_cls: object) -> None:
        """BasicOpponent should be instantiated with weak=False for strong."""
        from opponents.basic_opponent_wrapper import BasicOpponentWrapper

        BasicOpponentWrapper(weak=False, name="strong")
        mock_basic_opponent_cls.assert_called_once_with(weak=False)


# ---------------------------------------------------------------------------
# select_action
# ---------------------------------------------------------------------------


class TestBasicOpponentWrapperSelectAction:
    """Verify action selection delegates to internal BasicOpponent."""

    def test_returns_opponent_act_output(self, weak_wrapper: object) -> None:
        """select_action should return whatever _opponent.act returns."""
        expected = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        weak_wrapper._opponent.act.return_value = expected

        state = np.zeros(STATE_DIM, dtype=np.float32)
        result = weak_wrapper.select_action(state)

        weak_wrapper._opponent.act.assert_called_once_with(state)
        np.testing.assert_array_equal(result, expected)

    def test_deterministic_parameter_is_ignored(self, weak_wrapper: object) -> None:
        """Both deterministic=True and deterministic=False should call _opponent.act identically."""
        expected = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        weak_wrapper._opponent.act.return_value = expected

        state = np.zeros(STATE_DIM, dtype=np.float32)

        result_det = weak_wrapper.select_action(state, deterministic=True)
        result_stoch = weak_wrapper.select_action(state, deterministic=False)

        np.testing.assert_array_equal(result_det, expected)
        np.testing.assert_array_equal(result_stoch, expected)
        # _opponent.act was called twice (once per call), with only state
        assert weak_wrapper._opponent.act.call_count == 2


# ---------------------------------------------------------------------------
# No-op methods
# ---------------------------------------------------------------------------


class TestBasicOpponentWrapperNoOps:
    """All training/persistence methods should be no-ops or return empty."""

    def test_set_model_to_eval_is_noop(self, weak_wrapper: object) -> None:
        assert weak_wrapper._set_model_to_eval() is None

    def test_set_model_to_train_is_noop(self, weak_wrapper: object) -> None:
        assert weak_wrapper._set_model_to_train() is None

    def test_update_returns_empty_dict(self, weak_wrapper: object) -> None:
        result = weak_wrapper.update()
        assert result == {}

    def test_train_returns_empty_dict(self, weak_wrapper: object) -> None:
        states = np.zeros((1, *STATE_DIM))
        actions = np.zeros((1, *ACTION_DIM))
        rewards = np.zeros(1)
        next_states = np.zeros((1, *STATE_DIM))
        dones = np.zeros(1)
        result = weak_wrapper._train(states, actions, rewards, next_states, dones)
        assert result == {}

    def test_save_checkpoint_is_noop(self, weak_wrapper: object) -> None:
        assert weak_wrapper.save_checkpoint() is None

    def test_load_checkpoint_is_noop(self, weak_wrapper: object) -> None:
        assert weak_wrapper.load_checkpoint() is None


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


class TestBasicOpponentWrapperRepr:
    """Verify string representation format."""

    def test_weak_repr(self, weak_wrapper: object) -> None:
        assert repr(weak_wrapper) == "BasicOpponentWrapper(name='weak', weak=True)"

    def test_strong_repr(self, strong_wrapper: object) -> None:
        assert repr(strong_wrapper) == "BasicOpponentWrapper(name='strong', weak=False)"
