"""
@fileoverview: Registry for replay buffers and rollout buffers with generic decorator registration.
@description: The module defines two registries for Replay and Rollout Buffers. It implements the generic registry decorator pattern from src/utils/registry.py to allow for a simple registration of new buffers.
"""

from __future__ import annotations

import inspect

import torch

from configs import ReplayBufferConfig, RolloutBufferConfig
from replay_buffer.base import AbstractReplayBuffer
from replay_buffer.rollout_base import AbstractRolloutBuffer
from utils.registry import Registry

# Instantiation of generic registries for replay and rollout buffer.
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
        ValueError: If the buffer is not recognized.
    """
    mode = config.buffer_name.upper()
    buffer_size = config.buffer_size
    kwargs = config.kwargs if config.kwargs is not None else {}

    try:
        buffer_class = REPLAY_BUFFERS[mode]
    except KeyError:
        raise ValueError(f"Buffer mode '{mode}' is not recognized. Available buffers: {REPLAY_BUFFERS.available()}")

    # Inspector used to check if the buffer class requires state_dim or action_dim, and only pass them if needed.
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
        raise ValueError(f"Rollout buffer mode '{mode}' is not recognized. Available rollout buffers: {ROLLOUT_BUFFERS.available()}")

    return buffer_class(
        rollout_len=config.rollout_len,
        obs_shape=obs_shape,
        act_dim=act_dim,
        device=device,
        **kwargs,
    )


# call those imports to ensure buffers are registered
from replay_buffer import standard  # noqa: E402, F401
from replay_buffer import rollout_buffer  # noqa: E402, F401


if __name__ == "__main__":
    print("REPLAY_BUFFERS:", REPLAY_BUFFERS)
    print("ROLLOUT_BUFFERS:", ROLLOUT_BUFFERS)
