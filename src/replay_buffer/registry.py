"""Registry Module for Replay Buffer and Rollout Buffer initialization.

This module provides decorator-based registration for buffer classes using
the generic Registry pattern.

Example:
    @REPLAY_BUFFERS.register("STANDARD")
    class ReplayBuffer(AbstractReplayBuffer):
        ...

    buffer_cls = REPLAY_BUFFERS["STANDARD"]
    buffer = buffer_cls(buffer_size=1000)
"""

from __future__ import annotations

import inspect

import torch

from configs import ReplayBufferConfig, RolloutBufferConfig
from replay_buffer.base import AbstractReplayBuffer
from replay_buffer.rollout_base import AbstractRolloutBuffer
from utils.registry import Registry

# Create registries for different buffer types
REPLAY_BUFFERS: Registry[AbstractReplayBuffer] = Registry("replay_buffers")
ROLLOUT_BUFFERS: Registry[AbstractRolloutBuffer] = Registry("rollout_buffers")


def init_replay_buffer(
    config: ReplayBufferConfig,
    state_dim: tuple | None = None,
    action_dim: tuple | None = None,
) -> AbstractReplayBuffer:
    """Initialize a replay buffer from config.

    Args:
        config: Replay buffer configuration.
        state_dim: Optional state dimension for buffers that need it.
        action_dim: Optional action dimension for buffers that need it.

    Returns:
        Initialized replay buffer instance.

    Raises:
        ValueError: If buffer_name is not recognized.
    """
    mode = config.buffer_name.upper()
    buffer_size = config.buffer_size
    kwargs = config.kwargs if config.kwargs is not None else {}

    try:
        buffer_class = REPLAY_BUFFERS[mode]
    except KeyError:
        raise ValueError(
            f"Buffer mode '{mode}' is not recognized. "
            f"Available buffers: {REPLAY_BUFFERS.available()}"
        )

    # Inspect constructor to pass only supported arguments
    signature = inspect.signature(buffer_class.__init__)
    init_args: dict = {"buffer_size": buffer_size}

    if "state_dim" in signature.parameters and state_dim is not None:
        init_args["state_dim"] = state_dim
    if "action_dim" in signature.parameters and action_dim is not None:
        init_args["action_dim"] = action_dim

    init_args.update(kwargs)
    return buffer_class(**init_args)


def init_rollout_buffer(
    config: RolloutBufferConfig,
    obs_shape: tuple,
    act_dim: int,
    device: torch.device,
) -> AbstractRolloutBuffer:
    """Initialize a rollout buffer from config.

    Args:
        config: Rollout buffer configuration.
        obs_shape: Observation shape.
        act_dim: Action dimension.
        device: PyTorch device.

    Returns:
        Initialized rollout buffer instance.

    Raises:
        ValueError: If buffer_name is not recognized.
    """
    mode = config.buffer_name.upper()
    kwargs = config.kwargs if config.kwargs is not None else {}

    try:
        buffer_class = ROLLOUT_BUFFERS[mode]
    except KeyError:
        raise ValueError(
            f"Rollout buffer mode '{mode}' is not recognized. "
            f"Available rollout buffers: {ROLLOUT_BUFFERS.available()}"
        )

    return buffer_class(
        rollout_len=config.rollout_len,
        obs_shape=obs_shape,
        act_dim=act_dim,
        device=device,
        **kwargs,
    )


# Import buffer modules to trigger registration
# These imports MUST come after REPLAY_BUFFERS and ROLLOUT_BUFFERS are defined
from replay_buffer import standard  # noqa: E402, F401
from replay_buffer import rollout_buffer  # noqa: E402, F401


if __name__ == "__main__":
    print("REPLAY_BUFFERS:", REPLAY_BUFFERS)
    print("ROLLOUT_BUFFERS:", ROLLOUT_BUFFERS)
    print(repr(REPLAY_BUFFERS["STANDARD"](buffer_size=1000)))
