"""
@fileoverview: Implementation of a simple Replay Buffer for Reinforcement Learning
"""

import random

import numpy as np

from replay_buffer import AbstractReplayBuffer


class ReplayBuffer(AbstractReplayBuffer):
    def __init__(self, buffer_size: int):
        super().__init__(buffer_size)

    def sample_batch(self, batch_size: int) -> np.ndarray:
        if len(self) < batch_size:
            raise ValueError("Not enough samples in the replay buffer.")
        sampled_idxs = np.random.randint(0, len(self), size=batch_size)
        # Extract the sampled experiences
        return super().get_samples(sampled_idxs)
