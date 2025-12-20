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
