"""
@fileoverview: Implementation of a prioritized Replay Buffer for Reinforcement Learning
"""

import numpy as np
import torch
from replay_buffer import AbstractReplayBuffer

class PERBuffer(AbstractReplayBuffer):
    def __init__(self, buffer_size: int, state_dim: tuple, action_dim: tuple, alpha: float = 0.6, seq_length: int = 1):
        super().__init__(buffer_size)
        
        self.current_size = 0
        self.next_idx = 0
        self.alpha = alpha  # how much prioritization is used
        self.seq_length = seq_length # sequence length sampled from the buffer
        
        self.action_dim = action_dim if isinstance(action_dim, tuple) else (action_dim,)
        
        self.states = np.zeros((buffer_size, *state_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, *self.action_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.next_states = np.zeros((buffer_size, *state_dim), dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)

        self.priorities = np.zeros((buffer_size,), dtype=np.float32)
        self.max_priority = 1.0
        
    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool) -> None:
        i = self.next_idx
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = done
        self.priorities[i] = self.max_priority # set priority of new experience to max priority
        
        self.next_idx = (i + 1) % self.buffer_size
        self.current_size = min(self.current_size + 1, self.buffer_size)
        
    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, list[int], torch.Tensor]:
        if self.current_size < batch_size or self.seq_length > self.current_size:
            raise ValueError("Not enough samples in the replay buffer.")
        
        # Compute probabilities of sampling transitions
        probabilities = self.priorities[:self.current_size] ** self.alpha
        probabilities /= probabilities.sum()
        
        idxs_to_sample = np.random.choice(self.current_size, batch_size, p=probabilities)
        states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch = [], [], [], [], []
        
        for idx in idxs_to_sample:
            states_batch.append(self.states[idx:idx+self.seq_length])
            actions_batch.append(self.actions[idx:idx+self.seq_length])
            rewards_batch.append(self.rewards[idx:idx+self.seq_length])
            next_states_batch.append(self.next_states[idx:idx+self.seq_length])
            dones_batch.append(self.dones[idx:idx+self.seq_length])
        
        states_batch = torch.tensor(np.array(states_batch), dtype=torch.float32)
        actions_batch = torch.tensor(np.array(actions_batch), dtype=torch.float32)
        rewards_batch = torch.tensor(np.array(rewards_batch), dtype=torch.float32)
        next_states_batch = torch.tensor(np.array(next_states_batch), dtype=torch.float32)
        dones_batch = torch.tensor(np.array(dones_batch), dtype=torch.float32)
        

        return (states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch, idxs_to_sample)
    
    def update_priorities(self, idxs: list[int], td_errors: torch.Tensor) -> None:
        new_priorities = (np.abs(td_errors) + 1e-6).flatten()  # avoid zero priority
        for idx, priority in zip(idxs, new_priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)