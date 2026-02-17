"""
@fileoverview:  Abstract Replay Buffer Class to ensure that all replay buffer implement the same interface.
                This is really important for the training loop to work with different replay buffer implementations.
"""

from abc import ABC, abstractmethod

import numpy as np


class AbstractReplayBuffer(ABC):
    def __init__(self, buffer_size: int):
        self.buffer_size = buffer_size
        assert buffer_size > 0, "Buffer size must be positive."
        # Pre-allocate storage for efficiency
        self.storage = [None] * buffer_size
        self.next_idx = 0

    def get_samples(self, idxs: list[int]) -> np.ndarray:
        """Getter method for actually selecting elements from the replay buffer.

        Args:
            idxs (list[int]): List of indexes

        Returns:
            np.ndarray: Samples from the replay buffer based on the provided indices
        """
        states, actions, rewards, next_states, dones = [], [], [], [], []
        for idx in idxs:
            state, action, reward, next_state, done = self.storage[idx]
            states.append(np.array(state).squeeze())
            actions.append(np.array(action).squeeze())
            rewards.append(reward)
            next_states.append(np.array(next_state).squeeze())
            dones.append(done)

        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards).reshape(-1, 1)
        next_states = np.array(next_states)
        dones = np.array(dones).reshape(-1, 1)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Lenght of the Buffer is the actual amount of samples in the Buffer not the buffer size

        Returns:
            int: Amount of samples in the buffer
        """
        return len(self.storage) if self.storage[-1] is not None else self.next_idx

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(buffer_size={self.buffer_size}, current_size={len(self)})"

    def __str__(self):
        return f"{self.__class__.__name__} with size {self.buffer_size} and {len(self)} experiences stored."

    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        """Add an experience to the replay buffer.

        Args:
            state (np.ndarray): current state s_t
            action (np.ndarray): action a_t
            reward (float): reward for the state_action combo
            next_state (np.ndarray): next state s_t+1
            done (bool): flag that shows if we reached terminal state
        """
        experience = (state, action, reward, next_state, done)
        self.storage[self.next_idx] = experience
        # add one to the next index and wrap around if necessary
        self.next_idx = (self.next_idx + 1) % self.buffer_size

    @abstractmethod
    def sample_batch(self, batch_size: int) -> np.ndarray:
        """Utility method to sample a batch of experiences from the buffer.

        Args:
            batch_size (int): Number of experiences to sample
        Returns:
            np.ndarray: Batch of sampled experiences
        """
        raise NotImplementedError("sample_batch method must be implemented in subclasses.")

    def clear(self) -> None:
        """Reset the buffer to its initial empty state."""
        self.storage = [None] * self.buffer_size
        self.next_idx = 0
