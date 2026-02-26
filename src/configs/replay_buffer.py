"""
@fileoverview Module that contains all dataclass configurations for the replay buffer.

Each field can have metadata with a "help" key that is used for CLI argument descriptions.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(kw_only=True)
class AbstractBufferConfig:
    """Base Configuration dataclass for Replay Buffers

    Attributes:
        buffer_name (str): Name/type of the replay buffer.
        kwargs (Optional[dict[str, Any]]): Additional keyword arguments for replay buffer configuration
    """

    buffer_name: str = field(metadata={"help": "Name/type of the replay buffer"})
    kwargs: Optional[dict[str, Any]] = field(
        default=None,
        metadata={"help": "Additional keyword arguments for buffer configuration"},
    )


@dataclass(kw_only=True)
class ReplayBufferConfig(AbstractBufferConfig):
    """Configuration dataclass for Replay Buffer

    Attributes:
        buffer_size (int): Size of the replay buffer.
    """

    buffer_size: int = field(metadata={"help": "Replay buffer size (number of transitions to store)"})


@dataclass(kw_only=True)
class RolloutBufferConfig(AbstractBufferConfig):
    """
    Configuration for on-policy rollout buffers (e.g., PPO RolloutBuffer).

    Attributes:
        rollout_len: number of steps per rollout
    """

    rollout_len: int = field(metadata={"help": "Number of steps per PPO rollout"})
