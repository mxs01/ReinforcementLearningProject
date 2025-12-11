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
        sampled_idxs = [random.randint(0, self.next_idx - 1)
                        for _ in range(batch_size)]
        # Extract the sampled experiences
        return super().get_samples(sampled_idxs)
