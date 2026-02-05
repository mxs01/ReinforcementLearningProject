"""
@fileoverview: Implementation of a prioritized Replay Buffer for Reinforcement Learning
"""

import numpy as np
import torch

from replay_buffer import AbstractReplayBuffer


class PrioritizedLogsReplayBuffer(AbstractReplayBuffer):
    def __init__(self, buffer_size: int, alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        super().__init__(buffer_size)
        self.alpha = alpha  # controls how much prioritization is used
        self.beta = beta  # controls the amount of importance-sampling correction
        self.beta_increment = beta_increment

        self.priorities = np.zeros((buffer_size,), dtype=np.float32)
        self.max_priority = 1.0

    def add_experience(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool, log_prob=None) -> None:
        """Add an experience to the replay buffer.

        Args:
            state (np.ndarray): current state s_t
            action (np.ndarray): action a_t
            reward (float): reward for the state_action combo
            next_state (np.ndarray): next state s_t+1
            done (bool): flag that shows if we reached terminal state
            log_prob (float, optional): log probability of the action taken. Default is None.
        """
        
        experience = (state, action, reward, next_state, done, log_prob)
        self.storage[self.next_idx] = experience
        # add one to the next index and wrap around if necessary
        self.next_idx = (self.next_idx + 1) % self.buffer_size        
        self.priorities[self.next_idx] = self.max_priority
        
    def get_samples(self, idxs: list[int]) -> np.ndarray:
        """Getter method for actually selecting elements from the replay buffer.

        Args:
            idxs (list[int]): List of indexes

        Returns:
            np.ndarray: Samples from the replay buffer based on the provided indices
        """
        states, actions, rewards, next_states, dones, log_probs = [], [], [], [], [], []
        for idx in idxs:
            state, action, reward, next_state, done, log_prob = self.storage[idx]
            states.append(np.array(state).squeeze())
            actions.append(np.array(action).squeeze())
            rewards.append(reward)
            next_states.append(np.array(next_state).squeeze())
            dones.append(done)
            log_probs.append(np.array(log_prob).squeeze())

        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards).reshape(-1, 1)
        next_states = np.array(next_states)
        dones = np.array(dones).reshape(-1, 1)
        log_probs = np.array(log_probs).reshape(-1, 1)

        return states, actions, rewards, next_states, dones, log_probs

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, list[int], torch.Tensor]:
        if len(self) < batch_size:
            raise ValueError("Not enough samples in the replay buffer.")

        probs = self.priorities[: len(self)] ** self.alpha
        probs /= probs.sum()

        sampled_idxs = np.random.choice(len(self), batch_size, p=probs)

        # Calculate importance-sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (len(self) * probs[sampled_idxs]) ** (-self.beta)
        weights /= weights.max()

        # Extract the sampled experiences
        samples = self.get_samples(sampled_idxs)

        return samples, sampled_idxs, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, idxs: list[int], td_errors: np.ndarray) -> None:
        new_priorities = (np.abs(td_errors) + 1e-6).flatten()  # add small constant to avoid zero priority
        for idx, priority in zip(idxs, new_priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)
