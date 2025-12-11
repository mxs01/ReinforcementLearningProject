"""
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

import numpy as np

from agents.base import AbstractAgent

from replay_buffer.base import AbstractReplayBuffer


class SACNetwork(torch.nn.Module):
    def __init__(self, state_dim: tuple, action_dim: tuple):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        pass

    def forward(self, x):
        # Define the forward pass
        pass


class SACAgent(AbstractAgent):
    def select_action(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError("SAC action selection not implemented yet.")

    def train(self, replay_buffer: AbstractReplayBuffer) -> None:
        raise NotImplementedError("SAC training logic not implemented yet.")
