"""
@fileoverview: Abstract Rollout Buffer base class (on-policy) for PPO-style algorithms.
"""

from abc import ABC, abstractmethod
import numpy as np
import torch
from typing import Optional

from collections.abc import Iterator


class AbstractRolloutBuffer(ABC):
    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        log_prob: np.ndarray,
        value: np.ndarray,
        pink_noise: Optional[np.ndarray] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def is_full(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def compute_returns_and_advantages(self, last_value: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def minibatches(self, batch_size: int) -> Iterator[dict[str, torch.Tensor]]:
        """Yield minibatches as dicts for PPO updates."""
        raise NotImplementedError
