"""
@fileoverview: Registry Module for Dynamic Replay Buffer Initialization
"""

import importlib
import pkgutil
import inspect

import torch

from configs import ReplayBufferConfig, RolloutBufferConfig

from replay_buffer import AbstractReplayBuffer, AbstractRolloutBuffer
from replay_buffer import __path__ as replay_buffer_path

SKIPPED_MODULES = ["registry", "abstract_replay_buffer", "rollout_base"]
REPLAY_BUFFER_REGISTRY: dict[str, object] = {}
ROLLOUT_BUFFER_REGISTRY: dict[str, object] = {}


def fill_agent_registry_dynamically() -> None:
    """Utility Method to dynamically fill registry with all replay buffers from replay_buffer module.
    It ignores the specified modules.
    """
    for model in pkgutil.iter_modules(replay_buffer_path):
        # skip modules listed in SKIPPED_MODULES
        if model.name in SKIPPED_MODULES:
            continue

        # import the module dynamically
        module = importlib.import_module(f"replay_buffer.{model.name}")

        # iterate over all attributes in the module
        for subclass in dir(module):
            buffer = getattr(module, subclass)

            if not isinstance(buffer, type):
                continue

            # existing: off-policy replay buffers
            if issubclass(buffer, AbstractReplayBuffer) and buffer is not AbstractReplayBuffer:
                REPLAY_BUFFER_REGISTRY[model.name.upper()] = buffer

            # NEW: on-policy rollout buffers
            if issubclass(buffer, AbstractRolloutBuffer) and buffer is not AbstractRolloutBuffer:
                ROLLOUT_BUFFER_REGISTRY[model.name.upper()] = buffer


fill_agent_registry_dynamically()


def init_replay_buffer(config: ReplayBufferConfig, state_dim: None = None, action_dim: None = None) -> AbstractReplayBuffer:
    """Dynamic Initialization of the Replay Buffer.

    Args:
        agent_mode (str): name of rl_agent
        buffer_size (int): size of the replay buffer

    Raises:
        ValueError: Error if replay_buffer_mode is not in registry.

    Returns:
        nn.Module: Initialized Replay Buffer
    """
    mode = config.buffer_name.upper()
    buffer_size = config.buffer_size
    try:
        kwargs = config.kwargs if config.kwargs is not None else {}
        buffer_class = REPLAY_BUFFER_REGISTRY[mode]
    except KeyError:
        raise ValueError(f"Agent mode '{mode}' is not recognized. Available agents: {list(REPLAY_BUFFER_REGISTRY.keys())}")

    signature = inspect.signature(buffer_class.__init__)

    init_args = {"buffer_size": buffer_size}
    if "state_dim" in signature.parameters and state_dim is not None:
        init_args["state_dim"] = state_dim
    if "action_dim" in signature.parameters and action_dim is not None:
        init_args["action_dim"] = action_dim
    init_args.update(kwargs)
    return buffer_class(**init_args)


# separate initializer for rollout buffer (ON-POLICY / PPO)
def init_rollout_buffer(
    config: RolloutBufferConfig,
    obs_shape: tuple,
    act_dim: int,
    device: torch.device,
) -> AbstractRolloutBuffer:
    """
    Dynamic Initialization of the Rollout Buffer (ON-POLICY).
    """
    mode = config.buffer_name.upper()
    try:
        kwargs = config.kwargs if config.kwargs is not None else {}
        buffer_class = ROLLOUT_BUFFER_REGISTRY[mode]
    except KeyError:
        raise ValueError(f"Rollout buffer mode '{mode}' is not recognized. Available rollout buffers: {list(ROLLOUT_BUFFER_REGISTRY.keys())}")

    return buffer_class(
        rollout_len=config.rollout_len,
        obs_shape=obs_shape,
        act_dim=act_dim,
        device=device,
        **kwargs,
    )


if __name__ == "__main__":
    print("REPLAY:", REPLAY_BUFFER_REGISTRY)
    print("ROLLOUT:", ROLLOUT_BUFFER_REGISTRY)
    print(repr(REPLAY_BUFFER_REGISTRY["STANDARD"](buffer_size=1000)))
