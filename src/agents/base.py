"""
	@fileoverview Abstract class with clear interface to ensure easy swaps in the training logic.
"""
from abc import ABC, abstractmethod
import numpy as np


class AbstractAgent(ABC):
    @abstractmethod
    def select_action(self, state: np.ndarray):
        """Select an action based on the current state.

        Args:
            state (np.ndarray): The current state of the environment.

        Returns:
            np.ndarray: The action to be taken.
        """
        pass

    @abstractmethod
    def train(self, replay_buffer):
        """Train the agent using experiences from the replay buffer.

        Args:
            replay_buffer (AbstractReplayBuffer): The replay buffer containing experiences.
        """
        pass
