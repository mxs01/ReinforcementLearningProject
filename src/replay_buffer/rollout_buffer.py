"""
@fileoverview: Rollout Buffer for PPO (on-policy).
"""

import numpy as np
import torch
from dataclasses import dataclass
from replay_buffer.rollout_base import AbstractRolloutBuffer


@dataclass
class PPORollout:
    states: torch.Tensor
    actions: torch.Tensor
    log_probs_old: torch.Tensor
    values_old: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class RolloutBuffer(AbstractRolloutBuffer):
    def __init__(
        self,
        rollout_len: int,
        obs_shape: tuple,
        act_dim: int,
        gamma: float,
        gae_lambda: float,
        device: torch.device,
    ):
        self.rollout_len = int(rollout_len)
        self.obs_shape = tuple(obs_shape)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.ptr = 0
        self.full = False

        self.states = np.zeros((self.rollout_len, *self.obs_shape), dtype=np.float32)
        self.actions = np.zeros((self.rollout_len, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.rollout_len, 1), dtype=np.float32)
        self.dones = np.zeros((self.rollout_len, 1), dtype=np.float32)

        self.log_probs = np.zeros((self.rollout_len, 1), dtype=np.float32)
        self.values = np.zeros((self.rollout_len, 1), dtype=np.float32)

        self.advantages = np.zeros((self.rollout_len, 1), dtype=np.float32)
        self.returns = np.zeros((self.rollout_len, 1), dtype=np.float32)

    def add(self, state, action, reward, done, log_prob, value) -> None:
        # ---- shape safety ----
        state = np.asarray(state, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32).reshape(self.act_dim)

        reward = float(np.asarray(reward).reshape(-1)[0])
        log_prob = float(np.asarray(log_prob).reshape(-1)[0])
        value = float(np.asarray(value).reshape(-1)[0])

        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr, 0] = reward
        self.dones[self.ptr, 0] = float(done)
        self.log_probs[self.ptr, 0] = log_prob
        self.values[self.ptr, 0] = value

        self.ptr += 1
        if self.ptr >= self.rollout_len:
            self.full = True
            self.ptr = self.rollout_len

    def is_full(self) -> bool:
        return self.full

    def compute_returns_and_advantages(self, last_value: float) -> None:
        adv = 0.0
        last_value = float(last_value)

        for t in reversed(range(self.rollout_len)):
            next_v = last_value if t == self.rollout_len - 1 else float(self.values[t + 1, 0])
            mask = 1.0 - float(self.dones[t, 0])
            delta = float(self.rewards[t, 0]) + self.gamma * next_v * mask - float(self.values[t, 0])
            adv = delta + self.gamma * self.gae_lambda * mask * adv
            self.advantages[t, 0] = adv

        self.returns[:, 0] = self.advantages[:, 0] + self.values[:, 0]

        # ---- debug safety: finite checks ----
        if not np.isfinite(self.advantages).all():
            raise ValueError("Non-finite advantages in RolloutBuffer.")
        if not np.isfinite(self.returns).all():
            raise ValueError("Non-finite returns in RolloutBuffer.")

    def debug_summary(self) -> dict:
        """Quick numeric summary to log when buffer is full."""
        def _summ(x: np.ndarray):
            return {
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "min": float(np.min(x)),
                "max": float(np.max(x)),
            }

        return {
            "actions": _summ(self.actions),
            "rewards": _summ(self.rewards),
            "dones_frac": float(np.mean(self.dones)),
            "log_probs": _summ(self.log_probs),
            "values": _summ(self.values),
            "advantages": _summ(self.advantages),
            "returns": _summ(self.returns),
        }

    def _to_torch(self) -> PPORollout:
        return PPORollout(
            states=torch.tensor(self.states, device=self.device, dtype=torch.float32),
            actions=torch.tensor(self.actions, device=self.device, dtype=torch.float32),
            log_probs_old=torch.tensor(self.log_probs, device=self.device, dtype=torch.float32),
            values_old=torch.tensor(self.values, device=self.device, dtype=torch.float32),
            returns=torch.tensor(self.returns, device=self.device, dtype=torch.float32),
            advantages=torch.tensor(self.advantages, device=self.device, dtype=torch.float32),
        )

    def minibatches(self, batch_size: int):
        roll = self._to_torch()
        N = roll.states.shape[0]
        idxs = torch.randperm(N, device=self.device)
        for start in range(0, N, batch_size):
            mb = idxs[start: start + batch_size]
            yield {
                "states": roll.states[mb],
                "actions": roll.actions[mb],
                "log_probs_old": roll.log_probs_old[mb],
                "values_old": roll.values_old[mb],
                "returns": roll.returns[mb],
                "advantages": roll.advantages[mb],
            }
