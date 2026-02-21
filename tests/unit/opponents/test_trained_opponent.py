"""
Tests for TrainedOpponent and HockeyEnv_TrainedOpponent.

All external dependencies (torch.load, init_agent, HockeyEnv, etc.) are mocked
so these are pure unit tests.
"""

from __future__ import annotations

import numpy as np
from unittest.mock import MagicMock, patch
import torch

STATE_DIM = (18,)
ACTION_DIM = (4,)

_BASE_MOD = "opponents.base"


# ---------------------------------------------------------------------------
# TrainedOpponent.__init__
# ---------------------------------------------------------------------------


class TestTrainedOpponentInit:
    """Verify TrainedOpponent construction: checkpoint loading, agent setup."""

    @patch(f"{_BASE_MOD}.init_agent")
    @patch(f"{_BASE_MOD}.Checkpoint")
    @patch(f"{_BASE_MOD}.torch.load")
    def test_loads_checkpoint_and_initialises_agent(
        self,
        mock_torch_load: object,
        mock_checkpoint_cls: object,
        mock_init_agent: object,
    ) -> None:
        """Agent should be created from checkpoint, loaded, moved to device and set to eval."""
        from opponents.base import TrainedOpponent

        ckpt_dict = {"agent_config": "cfg", "state_dim": STATE_DIM, "action_dim": ACTION_DIM, "step": 1000}
        mock_torch_load.return_value = ckpt_dict.copy()

        mock_ckpt = MagicMock()
        mock_ckpt.agent_config = "cfg"
        mock_ckpt.state_dim = STATE_DIM
        mock_ckpt.action_dim = ACTION_DIM
        mock_checkpoint_cls.return_value = mock_ckpt

        mock_agent = MagicMock()
        policy_net = MagicMock()
        mock_agent.networks.__getitem__ = MagicMock(return_value=policy_net)
        mock_init_agent.return_value = mock_agent

        opponent = TrainedOpponent("fake/path.pth", device="cpu")

        mock_torch_load.assert_called_once_with("fake/path.pth", map_location="cpu", weights_only=False)
        mock_init_agent.assert_called_once_with(
            agent_config=mock_ckpt.agent_config,
            state_dim=mock_ckpt.state_dim,
            action_dim=mock_ckpt.action_dim,
            train_env=None,
            eval_env=None,
        )
        mock_agent.load_checkpoint.assert_called_once_with(mock_ckpt)
        mock_agent.networks.to.assert_called_once_with("cpu")
        mock_agent.networks.eval.assert_called_once()
        mock_agent.networks.__getitem__.assert_called_once_with("policy")
        assert opponent.policy_network is policy_net

    @patch(f"{_BASE_MOD}.init_agent")
    @patch(f"{_BASE_MOD}.Checkpoint")
    @patch(f"{_BASE_MOD}.torch.load")
    def test_step_key_popped_from_ckpt_dict(
        self,
        mock_torch_load: object,
        mock_checkpoint_cls: object,
        mock_init_agent: object,
    ) -> None:
        """The 'step' key should be removed before creating the Checkpoint."""
        from opponents.base import TrainedOpponent

        ckpt_dict = {"agent_config": "cfg", "state_dim": STATE_DIM, "action_dim": ACTION_DIM, "step": 500}
        mock_torch_load.return_value = ckpt_dict

        mock_ckpt = MagicMock()
        mock_ckpt.agent_config = "cfg"
        mock_ckpt.state_dim = STATE_DIM
        mock_ckpt.action_dim = ACTION_DIM
        mock_checkpoint_cls.return_value = mock_ckpt

        mock_agent = MagicMock()
        mock_agent.networks.__getitem__ = MagicMock(return_value=MagicMock())
        mock_init_agent.return_value = mock_agent

        TrainedOpponent("fake/path.pth", device="cpu")

        # Checkpoint should have been called WITHOUT the "step" key
        _, kwargs = mock_checkpoint_cls.call_args
        assert "step" not in kwargs
        # Also verify "step" was popped from the original dict
        assert "step" not in ckpt_dict


# ---------------------------------------------------------------------------
# TrainedOpponent.act
# ---------------------------------------------------------------------------


class TestTrainedOpponentAct:
    """Verify action selection: shape, clipping, no-grad inference."""

    @staticmethod
    @patch(f"{_BASE_MOD}.init_agent")
    @patch(f"{_BASE_MOD}.Checkpoint")
    @patch(f"{_BASE_MOD}.torch.load")
    def _make_opponent(
        policy_output_tensor: torch.Tensor,
        mock_torch_load: object,
        mock_checkpoint_cls: object,
        mock_init_agent: object,
    ) -> object:
        """Helper: build a TrainedOpponent whose policy_network returns *policy_output_tensor*."""
        from opponents.base import TrainedOpponent

        mock_torch_load.return_value = {"agent_config": "c", "state_dim": STATE_DIM, "action_dim": ACTION_DIM}

        mock_ckpt = MagicMock()
        mock_ckpt.agent_config = "c"
        mock_ckpt.state_dim = STATE_DIM
        mock_ckpt.action_dim = ACTION_DIM
        mock_checkpoint_cls.return_value = mock_ckpt

        mock_policy = MagicMock()
        mock_policy.return_value = policy_output_tensor

        mock_agent = MagicMock()
        mock_agent.networks.__getitem__ = MagicMock(return_value=mock_policy)
        mock_init_agent.return_value = mock_agent

        return TrainedOpponent("fake.pth", device="cpu")

    def test_act_returns_correct_shape(self) -> None:
        """act() should return an array of shape (4,)."""
        output_tensor = torch.tensor([[0.1, -0.2, 0.3, 0.4]])
        opponent = self._make_opponent(output_tensor)

        obs = np.zeros(STATE_DIM, dtype=np.float32)
        action = opponent.act(obs)

        assert isinstance(action, np.ndarray)
        assert action.shape == ACTION_DIM

    def test_act_clips_values_to_minus_one_plus_one(self) -> None:
        """Values outside [-1, 1] must be clipped."""
        output_tensor = torch.tensor([[2.5, -3.0, 0.5, 1.5]])
        opponent = self._make_opponent(output_tensor)

        obs = np.zeros(STATE_DIM, dtype=np.float32)
        action = opponent.act(obs)

        np.testing.assert_array_less(action, 1.0 + 1e-7)  # all <= 1
        np.testing.assert_array_less(-1.0 - 1e-7, action)  # all >= -1
        np.testing.assert_allclose(action, [1.0, -1.0, 0.5, 1.0])


# ---------------------------------------------------------------------------
# HockeyEnv_TrainedOpponent
# ---------------------------------------------------------------------------


class TestHockeyEnvTrainedOpponent:
    """Verify the custom env wrapper: action_space and step logic."""

    @patch(f"{_BASE_MOD}.TrainedOpponent")
    @patch(f"{_BASE_MOD}.HockeyEnv.__init__", return_value=None)
    def test_action_space_shape(self, mock_hockey_init: object, mock_trained_opponent_cls: object) -> None:
        """action_space should be Box(-1,1, shape=(4,))."""
        from opponents.base import HockeyEnv_TrainedOpponent

        env = HockeyEnv_TrainedOpponent(model_path="fake.pth")

        assert env.action_space.shape == (4,)
        assert env.action_space.low.min() == -1.0
        assert env.action_space.high.max() == 1.0

    @patch(f"{_BASE_MOD}.TrainedOpponent")
    @patch(f"{_BASE_MOD}.HockeyEnv.step")
    @patch(f"{_BASE_MOD}.HockeyEnv.obs_agent_two")
    @patch(f"{_BASE_MOD}.HockeyEnv.__init__", return_value=None)
    def test_step_combines_actions_via_hstack(
        self,
        mock_hockey_init: object,
        mock_obs_agent_two: object,
        mock_hockey_step: object,
        mock_trained_opponent_cls: object,
    ) -> None:
        """step() should hstack player1 action with opponent action and call super().step()."""
        from opponents.base import HockeyEnv_TrainedOpponent

        obs2 = np.array([0.1] * 18, dtype=np.float32)
        mock_obs_agent_two.return_value = obs2

        a2 = np.array([0.5, -0.5, 0.3, -0.3], dtype=np.float32)
        mock_opponent_instance = MagicMock()
        mock_opponent_instance.act.return_value = a2
        mock_trained_opponent_cls.return_value = mock_opponent_instance

        mock_hockey_step.return_value = (np.zeros(18), 0.0, False, False, {})

        env = HockeyEnv_TrainedOpponent(model_path="fake.pth")

        player_action = np.array([1.0, -1.0, 0.0, 0.5], dtype=np.float32)
        env.step(player_action)

        # Verify super().step was called with the combined 8-dim action
        called_action = mock_hockey_step.call_args[0][0]
        expected = np.hstack([player_action, a2])
        np.testing.assert_array_equal(called_action, expected)
        assert called_action.shape == (8,)
