"""
@author: Dominique Mayer
@fileoverview: Rollout Buffer for PPO (on-policy).

Stores one on-policy rollout and computes GAE advantages + returns.
The buffer additionally stores exploration noise and the pre-squash latent actions (z)
to keep likelihood computation consistent for colored-noise rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator
from typing import Sequence

import numpy as np
import torch

from replay_buffer.rollout_base import AbstractRolloutBuffer
from replay_buffer.registry import ROLLOUT_BUFFERS


@dataclass
class PPORollout:
    """Torch rollout batch for PPO updates."""

    states: torch.Tensor
    actions: torch.Tensor
    log_probs_old: torch.Tensor
    values_old: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    noises: torch.Tensor
    zs: torch.Tensor


@ROLLOUT_BUFFERS.register("ROLLOUT_BUFFER")
class RolloutBuffer(AbstractRolloutBuffer):
    def __init__(
        self,
        rollout_len: int,
        obs_shape: tuple,
        act_dim: int,
        gamma: float,
        gae_lambda: float,
        device: torch.device,
    ) -> None:
        """Rollout buffer for PPO-style on-policy updates.

        Args:
            rollout_len (int): number of steps stored per rollout
            obs_shape (tuple): observation shape (e.g. (obs_dim,))
            act_dim (int): action dimension
            gamma (float): discount factor
            gae_lambda (float): GAE lambda (bias/variance trade-off)
            device (torch.device): target device for minibatch tensors
        """
        self.rollout_len = int(rollout_len)
        self.obs_shape = tuple(obs_shape)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.device = device

        self.reset()

    def reset(self) -> None:
        """Clear the buffer and allocate storage."""
        self.ptr = 0
        self.full = False

        # rollout (filled during env interaction)
        self.states = np.zeros((self.rollout_len, *self.obs_shape), dtype=np.float32)
        self.actions = np.zeros((self.rollout_len, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros((self.rollout_len, 1), dtype=np.float32)
        self.dones = np.zeros((self.rollout_len, 1), dtype=np.float32)

        # old policy quantities (needed for PPO ratio + value clipping)
        self.log_probs = np.zeros((self.rollout_len, 1), dtype=np.float32)
        self.values = np.zeros((self.rollout_len, 1), dtype=np.float32)

        # after rollout is complete
        self.advantages = np.zeros((self.rollout_len, 1), dtype=np.float32)
        self.returns = np.zeros((self.rollout_len, 1), dtype=np.float32)

        # exploration bookkeeping (for colored-noise rollouts)
        self.noises = np.zeros((self.rollout_len, self.act_dim), dtype=np.float32)
        self.zs = np.zeros((self.rollout_len, self.act_dim), dtype=np.float32)

    def add(
        self,
        state: np.ndarray | Sequence[float],
        action: np.ndarray | Sequence[float],
        reward: float | np.ndarray,
        done: bool | float | np.ndarray,
        log_prob: float | np.ndarray,
        value: float | np.ndarray,
        noise: np.ndarray | Sequence[float] | None = None,
        z: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Add one transition to the rollout.

        Args:
            state: observation at time t
            action: executed action at time t
            reward: reward observed after executing the action
            done: episode termination flag
            log_prob: log pi(a_t | s_t) under behavior policy
            value: V(s_t) under behavior critic
            noise: exploration noise eps_t (optional, used for colored-noise PPO)
            z: pre-squash latent action z_t (optional, for tanh-squashed likelihood)
        """
        # shape safety and dtype normalization
        state_np = np.asarray(state, dtype=np.float32)
        action_np = np.asarray(action, dtype=np.float32).reshape(self.act_dim)

        if noise is None:
            noise_np = np.zeros((self.act_dim,), dtype=np.float32)
        else:
            noise_np = np.asarray(noise, dtype=np.float32).reshape(self.act_dim)

        if z is None:
            z_np = np.zeros((self.act_dim,), dtype=np.float32)
        else:
            z_np = np.asarray(z, dtype=np.float32).reshape(self.act_dim)

        reward_f = float(np.asarray(reward).reshape(-1)[0])
        log_prob_f = float(np.asarray(log_prob).reshape(-1)[0])
        value_f = float(np.asarray(value).reshape(-1)[0])

        # write into storage at current pointer
        self.states[self.ptr] = state_np
        self.actions[self.ptr] = action_np
        self.rewards[self.ptr, 0] = reward_f
        self.dones[self.ptr, 0] = float(done)

        self.log_probs[self.ptr, 0] = log_prob_f
        self.values[self.ptr, 0] = value_f

        self.noises[self.ptr] = noise_np
        self.zs[self.ptr] = z_np

        # advance pointer and check for full rollout
        self.ptr += 1
        if self.ptr >= self.rollout_len:
            self.full = True
            self.ptr = self.rollout_len  # safety clamp

    def is_full(self) -> bool:
        """Return True if the rollout has reached rollout_len steps."""
        return self.full

    def compute_returns_and_advantages(self, last_value: float) -> None:
        """Compute GAE advantages and returns in-place.

        Args:
            last_value (float): bootstrap value V(s_T) for the last next-state
        """
        adv = 0.0
        last_value_f = float(last_value)

        T = self.rollout_len if self.full else self.ptr
        if T <= 0:
            return

        # GAE backward recursion
        for t in reversed(range(T)):
            next_v = last_value_f if t == T - 1 else float(self.values[t + 1, 0])
            mask = 1.0 - float(self.dones[t, 0])  # 0 if done else 1
            delta = float(self.rewards[t, 0]) + self.gamma * next_v * mask - float(self.values[t, 0])

            adv = delta + self.gamma * self.gae_lambda * mask * adv
            self.advantages[t, 0] = adv

        self.returns[:T, 0] = self.advantages[:T, 0] + self.values[:T, 0]

        # debug safety: finite checks
        if not np.isfinite(self.advantages[:T]).all():
            raise ValueError("Non-finite advantages in RolloutBuffer.")
        if not np.isfinite(self.returns[:T]).all():
            raise ValueError("Non-finite returns in RolloutBuffer.")

    def debug_summary(self) -> dict:
        """Quick numeric summary of the current buffer contents.

        Useful to log once per rollout to catch NaNs or scale issues.
        """

        def _summ(x: np.ndarray) -> dict[str, float]:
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
        """Convert the currently stored rollout to torch tensors."""
        T = self.rollout_len if self.full else self.ptr

        return PPORollout(
            states=torch.tensor(self.states[:T], device=self.device, dtype=torch.float32),
            actions=torch.tensor(self.actions[:T], device=self.device, dtype=torch.float32),
            log_probs_old=torch.tensor(self.log_probs[:T, 0], device=self.device, dtype=torch.float32),
            values_old=torch.tensor(self.values[:T, 0], device=self.device, dtype=torch.float32),
            returns=torch.tensor(self.returns[:T, 0], device=self.device, dtype=torch.float32),
            advantages=torch.tensor(self.advantages[:T, 0], device=self.device, dtype=torch.float32),
            noises=torch.tensor(self.noises[:T], device=self.device, dtype=torch.float32),
            zs=torch.tensor(self.zs[:T], device=self.device, dtype=torch.float32),
        )

    def size(self) -> int:
        """Return the number of currently stored steps."""
        return self.rollout_len if self.full else self.ptr

    def minibatches(self, batch_size: int) -> Iterator[dict[str, torch.Tensor]]:
        """Yield randomized PPO minibatches from the current rollout.

        Args:
            batch_size (int): number of samples per minibatch

        Yields:
            dict[str, torch.Tensor]: minibatch with keys matching PPOAgent.training_step_rollout()
        """
        roll = self._to_torch()
        N = int(roll.states.shape[0])
        if N == 0:
            return

        perm = torch.randperm(N, device=self.device)
        for start in range(0, N, int(batch_size)):
            mb = perm[start : start + int(batch_size)]
            yield {
                "states": roll.states[mb],
                "actions": roll.actions[mb],
                "log_probs_old": roll.log_probs_old[mb],
                "values_old": roll.values_old[mb],
                "returns": roll.returns[mb],
                "advantages": roll.advantages[mb],
                "noises": roll.noises[mb],
                "zs": roll.zs[mb],
            }
