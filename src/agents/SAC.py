"""
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

import numpy as np

from agents.base import AbstractAgent

from ..replay_buffer.base import AbstractReplayBuffer


class SACAgent(AbstractAgent):

    def select_action(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError("SAC action selection not implemented yet.")

    def train(self, replay_buffer: AbstractReplayBuffer) -> None:
        raise NotImplementedError("SAC training logic not implemented yet.")
