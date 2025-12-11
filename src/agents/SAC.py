"""
@fileoverview: This module contains the training logic and the arguments parser for the training script.
"""

from agents.base import AbstractAgent


class SACAgent(AbstractAgent):
    def __init__(self, config) -> None:
        super().__init__(config)
        # Initialize SAC-specific components here

    def select_action(self, state):
        raise NotImplementedError("SAC action selection not implemented yet.")

    def train(self, replay_buffer):
        raise NotImplementedError("SAC training logic not implemented yet.")
