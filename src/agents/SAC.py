"""
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from dataclasses import dataclass

import numpy as np
import torch
from replay_buffer.base import AbstractReplayBuffer

from agents.base import AbstractAgent


class SACNetwork(torch.nn.Module):
    def __init__(self, state_dim: tuple, action_dim: tuple):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Define the forward pass
        raise NotImplementedError("Forward pass not implemented yet.")


class SACAgent(AbstractAgent):
    def __init__(self, state_dim: tuple, action_dim: tuple, config: dataclass) -> None:
        super().__init__(state_dim=state_dim, action_dim=action_dim,
                         agent_config=config, model=SACNetwork)

    def select_action(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError("SAC action selection not implemented yet.")

    def train(self, replay_buffer: AbstractReplayBuffer) -> None:
        raise NotImplementedError("SAC training logic not implemented yet.")
