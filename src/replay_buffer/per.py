"""
@fileoverview: Implementation of a prioritized Replay Buffer for Reinforcement Learning
"""

import numpy as np
import torch
from typing import List, Tuple

from replay_buffer import AbstractReplayBuffer


class PERBuffer(AbstractReplayBuffer):
    def __init__(self, buffer_size: int, state_dim: tuple, action_dim: tuple, alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001, seg_length: int = 1):
        super().__init__(buffer_size)
        
        self.current_size = 0
        self.next_idx = 0
        self.alpha = alpha  # controls how much prioritization is used
        self.beta = beta  # controls the amount of importance-sampling correction
        self.beta_increment = beta_increment
        self.seg_length = seg_length
        
        self.action_dim = action_dim if isinstance(action_dim, tuple) else (action_dim,)
        
        self.states = np.zeros((buffer_size, *state_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, *self.action_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.next_states = np.zeros((buffer_size, *state_dim), dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)

        self.priorities = np.zeros((buffer_size,), dtype=np.float32)
        self.max_priority = 1.0

    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        idx = self.next_idx
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        
        self.priorities[idx] = self.max_priority
        
        self.next_idx = (idx +1) % self.buffer_size
        self.current_size = min(self.current_size +1, self.buffer_size)
        
    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, list[int], torch.Tensor]:
        if len(self) < batch_size:
            raise ValueError("Not enough samples in the replay buffer.")
        
        actual_size = self.current_size - self.seg_length
        if actual_size < 0:
            return None

        probs = self.priorities[:actual_size] ** self.alpha
        probs /= probs.sum()

        sampled_idxs = np.random.choice(actual_size, batch_size, p=probs)

        # Calculate importance-sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (actual_size * probs[sampled_idxs]) ** (-self.beta)
        weights /= weights.max()

        s_batch, a_batch, r_batch, ns_batch, d_batch = [], [], [], [], []
        for i in sampled_idxs:
            s_batch.append(self.states[i:i+self.seg_length])
            a_batch.append(self.actions[i:i+self.seg_length])
            r_batch.append(self.rewards[i:i+self.seg_length])
            ns_batch.append(self.next_states[i:i+self.seg_length])
            d_batch.append(self.dones[i:i+self.seg_length])

        return (
            torch.tensor(np.array(s_batch), dtype=torch.float32),
            torch.tensor(np.array(a_batch), dtype=torch.float32),
            torch.tensor(np.array(r_batch), dtype=torch.float32),
            torch.tensor(np.array(ns_batch), dtype=torch.float32),
            torch.tensor(np.array(d_batch), dtype=torch.float32),
            sampled_idxs,
            torch.tensor(weights, dtype=torch.float32)
        )

    def update_priorities(self, idxs: list[int], td_errors: np.ndarray) -> None:
        new_priorities = (np.abs(td_errors) + 1e-6).flatten()  # add small constant to avoid zero priority
        for idx, priority in zip(idxs, new_priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)