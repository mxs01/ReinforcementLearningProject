"""
@fileoverview Module that contains all dataclass configurations for the replay buffer.
"""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(kw_only=True)
class AbstractBufferConfig:
    """Base Configuration dataclass for Replay Buffers
    Attributes:
            buffer_name (str): Name/type of the replay buffer.
            kwargs (Optional[dict[str, Any]]): Additional keyword arguments for replay buffer configuration
    """

    buffer_name: str
    kwargs: Optional[dict[str, Any]] = None


@dataclass(kw_only=True)
class ReplayBufferConfig(AbstractBufferConfig):
    """Configuration dataclass for Replay Buffer
    Attributes:
                        buffer_size (int): Size of the replay buffer.
    """
    buffer_size: int


@dataclass(kw_only=True)
class RolloutBufferConfig(AbstractBufferConfig):
    """
    Configuration for on-policy rollout buffers (e.g., PPO RolloutBuffer).

    Attributes:
        rollout_len: number of steps per rollout
    """
    rollout_len: int
