"""
Tests for utils.load_checkpoint.load_checkpoint
"""

from unittest.mock import MagicMock, patch

from configs.agents import Checkpoint
from utils.load_checkpoint import load_checkpoint


class TestLoadCheckpoint:
    """Tests for the load_checkpoint function."""

    @patch("utils.load_checkpoint.torch")
    def test_returns_checkpoint_dataclass(self, mock_torch: MagicMock) -> None:
        mock_torch.load.return_value = {
            "agent_config": MagicMock(),
            "networks_state_dict": {"net": "state"},
            "optimizers_state_dict": {"opt": "state"},
            "action_dim": (4,),
            "state_dim": (18,),
        }
        mock_torch.device.return_value = "cpu"

        result = load_checkpoint("some/path.pth")

        assert isinstance(result, Checkpoint)

    @patch("utils.load_checkpoint.torch")
    def test_step_key_is_removed(self, mock_torch: MagicMock) -> None:
        data = {
            "agent_config": MagicMock(),
            "networks_state_dict": {"net": "state"},
            "optimizers_state_dict": {"opt": "state"},
            "action_dim": (4,),
            "state_dim": (18,),
            "step": 5000,
        }
        mock_torch.load.return_value = data
        mock_torch.device.return_value = "cpu"

        result = load_checkpoint("some/path.pth")

        assert isinstance(result, Checkpoint)
        assert not hasattr(result, "step") or "step" not in result.__dict__

    @patch("utils.load_checkpoint.torch")
    def test_without_step_key_still_works(self, mock_torch: MagicMock) -> None:
        mock_torch.load.return_value = {
            "agent_config": MagicMock(),
            "networks_state_dict": {"net": "state"},
            "optimizers_state_dict": {"opt": "state"},
            "action_dim": (4,),
            "state_dim": (18,),
        }
        mock_torch.device.return_value = "cpu"

        result = load_checkpoint("some/path.pth")

        assert isinstance(result, Checkpoint)

    @patch("utils.load_checkpoint.torch")
    def test_torch_load_called_with_cpu_device(self, mock_torch: MagicMock) -> None:
        mock_torch.load.return_value = {
            "agent_config": MagicMock(),
            "networks_state_dict": {},
            "optimizers_state_dict": {},
            "action_dim": (4,),
            "state_dim": (18,),
        }
        mock_torch.device.return_value = "cpu"

        load_checkpoint("model.pth")

        mock_torch.load.assert_called_once_with(
            "model.pth",
            map_location=mock_torch.device("cpu"),
        )
