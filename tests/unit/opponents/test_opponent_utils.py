"""
Tests for opponents.utils.load_opponent_model.

All filesystem and gym interactions are mocked.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

STATE_DIM = (18,)
ACTION_DIM = (4,)

_UTILS_MOD = "opponents.utils"


class TestLoadOpponentModel:
    """Verify load_opponent_model dispatches correctly for custom and built-in opponents."""

    @patch(f"{_UTILS_MOD}.gym.make")
    @patch(f"{_UTILS_MOD}.os.path.exists", return_value=True)
    @patch(f"{_UTILS_MOD}.OPPONENTS_MODEL_DIR", "/fake/opponents/models")
    def test_custom_opponent_valid_path_calls_gym_make(self, mock_exists: object, mock_gym_make: object) -> None:
        """Custom opponent with existing file should call gym.make with HockeyEnv-TrainedOpponent."""
        from opponents.utils import load_opponent_model

        mock_env = MagicMock()
        mock_gym_make.return_value = mock_env

        result = load_opponent_model("best_model.pth", apply_custom_opponent=True)

        mock_exists.assert_called_once_with("/fake/opponents/models/best_model.pth")
        mock_gym_make.assert_called_once_with(
            "HockeyEnv-TrainedOpponent",
            disable_env_checker=True,
            model_path="/fake/opponents/models/best_model.pth",
        )
        assert result is mock_env

    @patch(f"{_UTILS_MOD}.os.path.exists", return_value=False)
    @patch(f"{_UTILS_MOD}.OPPONENTS_MODEL_DIR", "/fake/opponents/models")
    def test_custom_opponent_missing_file_raises_file_not_found(self, mock_exists: object) -> None:
        """Custom opponent with non-existent file should raise FileNotFoundError."""
        from opponents.utils import load_opponent_model

        with pytest.raises(FileNotFoundError, match="Opponent model file not found at path"):
            load_opponent_model("missing.pth", apply_custom_opponent=True)

    @patch(f"{_UTILS_MOD}.gym.make")
    def test_non_custom_opponent_calls_hockey_one_v0(self, mock_gym_make: object) -> None:
        """Non-custom opponent should call gym.make('Hockey-One-v0', ...)."""
        from opponents.utils import load_opponent_model

        mock_env = MagicMock()
        mock_gym_make.return_value = mock_env

        result = load_opponent_model("ignored.pth", apply_custom_opponent=False)

        mock_gym_make.assert_called_once_with(
            "Hockey-One-v0",
            disable_env_checker=True,
            weak_opponent=False,
        )
        assert result is mock_env

    @patch(f"{_UTILS_MOD}.gym.make")
    @patch(f"{_UTILS_MOD}.os.path.exists", return_value=True)
    @patch(f"{_UTILS_MOD}.OPPONENTS_MODEL_DIR", "/my/custom/dir")
    def test_path_construction_uses_opponents_model_dir(self, mock_exists: object, mock_gym_make: object) -> None:
        """Path should be os.path.join(OPPONENTS_MODEL_DIR, model_filename)."""
        from opponents.utils import load_opponent_model

        mock_gym_make.return_value = MagicMock()

        load_opponent_model("agent_v2.pth", apply_custom_opponent=True)

        mock_exists.assert_called_once_with("/my/custom/dir/agent_v2.pth")
        mock_gym_make.assert_called_once_with(
            "HockeyEnv-TrainedOpponent",
            disable_env_checker=True,
            model_path="/my/custom/dir/agent_v2.pth",
        )
