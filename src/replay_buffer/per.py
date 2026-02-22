"""
@fileoverview: Implementation of a prioritized Replay Buffer for Reinforcement Learning
"""

import numpy as np
import torch
from replay_buffer import AbstractReplayBuffer


class PERBuffer(AbstractReplayBuffer):
    def __init__(self, buffer_size: int, state_dim: tuple, action_dim: tuple, alpha_buffer: float = 0.6, seq_length: int = 1):
        super().__init__(buffer_size)

        self.current_size = 0
        self.next_idx = 0
        self.alpha_buffer = alpha_buffer  # how much prioritization is used
        self.seq_length = seq_length  # sequence length sampled from the buffer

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
        self.priorities[i] = self.max_priority  # set priority of new experience to max priority

        self.next_idx = (i + 1) % self.buffer_size
        self.current_size = min(self.current_size + 1, self.buffer_size)

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, list[int], torch.Tensor]:
        if self.current_size < batch_size or self.seq_length > self.current_size:
            raise ValueError("Not enough samples in the replay buffer.")

        # Compute probabilities of sampling transitions
        # probabilities = self.priorities[:(self.current_size-self.seq_length)] ** self.alpha_buffer

        # zero_prob_mask = np.arange(self.next_idx - self.seq_length + 1, self.next_idx + 1) % self.buffer_size
        # probabilities[zero_prob_mask] = 0

        # probabilities /= probabilities.sum()

        valid_sampling_range = self.current_size - self.seq_length
        probabilities = self.priorities[:valid_sampling_range] ** self.alpha_buffer

        # 2. Identify the 'Danger Zone' (transitions bridging old and new data).
        # The transitions starting within seq_length steps before next_idx are 'broken'.
        danger_zone = np.arange(self.next_idx - self.seq_length + 1, self.next_idx + 1)
        zero_prob_mask = danger_zone % self.buffer_size

        # 3. CRITICAL FIX: Only mask indices that exist in our 'probabilities' slice.
        # Without this check, you get the IndexError: index out of bounds.
        valid_mask_indices = zero_prob_mask[zero_prob_mask < len(probabilities)]
        probabilities[valid_mask_indices] = 0

        # 4. Re-normalize safely.
        p_sum = probabilities.sum()
        if p_sum > 0:
            probabilities /= p_sum
        else:
            # If the entire buffer is 'danger zone' (tiny buffer), fallback to uniform
            probabilities = np.ones_like(probabilities) / len(probabilities)

        idxs_to_sample = np.random.choice(valid_sampling_range, batch_size, p=probabilities)
        states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch = [], [], [], [], []

        for idx in idxs_to_sample:
            seq_idxs = [(idx + i) % self.buffer_size for i in range(self.seq_length)]
            states_batch.append(self.states[seq_idxs])
            actions_batch.append(self.actions[seq_idxs])
            rewards_batch.append(self.rewards[seq_idxs])
            next_states_batch.append(self.next_states[seq_idxs])
            dones_batch.append(self.dones[seq_idxs])

        states_batch = torch.tensor(np.stack(states_batch), dtype=torch.float32)
        actions_batch = torch.tensor(np.stack(actions_batch), dtype=torch.float32)
        rewards_batch = torch.tensor(np.stack(rewards_batch), dtype=torch.float32)
        next_states_batch = torch.tensor(np.stack(next_states_batch), dtype=torch.float32)
        dones_batch = torch.tensor(np.stack(dones_batch), dtype=torch.float32)

        return (states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch, idxs_to_sample)

    def update_priorities(self, idxs: list[int], td_errors: torch.Tensor) -> None:
        if isinstance(td_errors, torch.Tensor):
            td_errors = td_errors.detach().cpu().numpy()
        new_priorities = (np.abs(td_errors) + 1e-6).flatten()  # avoid zero priority
        for idx, priority in zip(idxs, new_priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
