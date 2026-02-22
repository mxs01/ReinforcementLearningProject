"""
@fileoverview: Implementation of a prioritized Replay Buffer for Reinforcement Learning
"""

import numpy as np
import torch

from replay_buffer import AbstractReplayBuffer


class PrioritizedReplayBuffer(AbstractReplayBuffer):
    def __init__(self, buffer_size: int, alpha_buffer: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        super().__init__(buffer_size)
        self.alpha_buffer = alpha_buffer  # controls how much prioritization is used
        self.beta = beta  # controls the amount of importance-sampling correction
        self.beta_increment = beta_increment

        self.priorities = np.zeros((buffer_size,), dtype=np.float32)
        self.max_priority = 1.0

    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        super().add_experience(state, action, reward, next_state, done)
        self.priorities[self.next_idx] = self.max_priority

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, list[int], torch.Tensor]:
        if len(self) < batch_size:
            raise ValueError("Not enough samples in the replay buffer.")

        probs = self.priorities[: len(self)] ** self.alpha_buffer
        probs /= probs.sum()

        sampled_idxs = np.random.choice(len(self), batch_size, p=probs)

        # Calculate importance-sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (len(self) * probs[sampled_idxs]) ** (-self.beta)
        weights /= weights.max()

        # Extract the sampled experiences
        samples = super().get_samples(sampled_idxs)

        return samples, sampled_idxs, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, idxs: list[int], td_errors: np.ndarray) -> None:
        if isinstance(td_errors, torch.Tensor):
            td_errors = td_errors.detach().cpu().numpy()
        new_priorities = (np.abs(td_errors) + 1e-6).flatten()  # add small constant to avoid zero priority
        for idx, priority in zip(idxs, new_priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)

    def clear(self) -> None:
        """Reset buffer and priority arrays to initial empty state."""
        super().clear()
        self.priorities = np.zeros((self.buffer_size,), dtype=np.float32)
        self.max_priority = 1.0
