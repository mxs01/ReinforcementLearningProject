"""
@fileoverview Module that contains all dataclass configurations for the replay buffer.
"""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ReplayBufferConfig:
    """Configuration dataclass for Replay Buffer
    Attributes:
                        buffer_name (str): Name/type of the replay buffer.
                        buffer_size (int): Size of the replay buffer.
                        kwargs (Optional[dict[str, Any]]): Additional keyword arguments for replay buffer configuration
    """

    buffer_name: str
    buffer_size: int
    kwargs: Optional[dict[str, Any]] = None


@dataclass
class RolloutBufferConfig:
    """
    Configuration for on-policy rollout buffers (e.g., PPO RolloutBuffer).

    Attributes:
        buffer_name: name/type of the rollout buffer (e.g. "ROLLOUT_BUFFER" depending on registry key)
        rollout_len: number of steps per rollout
        kwargs: additional params (e.g., gamma, gae_lambda)
    """

    buffer_name: str
    rollout_len: int
    kwargs: Optional[dict[str, Any]] = None
