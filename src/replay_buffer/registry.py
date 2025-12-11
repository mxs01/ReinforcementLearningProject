"""
	@author: Maximilian Schnitt
	@fileoverview: Registry Module for Dynamic Replay Buffer Initialization
"""
import importlib
import pkgutil
from typing import Any
from replay_buffer import __path__ as replay_buffer_path
from replay_buffer import AbstractReplayBuffer
from utils.custom_parser import ReplayBufferConfig

SKIPPED_MODULES = ["registry", "abstract_replay_buffer"]
REPLAY_BUFFER_REGISTRY: dict[str, object] = {}


def fill_agent_registry_dynamically() -> None:
    """Utility Method to dynamically fill registry with all replay buffers from replay_buffer module. 
    It ignores the specified modules.

    Args:
        skipped_modules (list[str]): List of module names to skip
    """
    for model in pkgutil.iter_modules(replay_buffer_path):
        # skip modules listed in SKIPPED_MODULES
        if model.name in SKIPPED_MODULES:
            continue

        # import the module dynamically
        print(__package__)
        module = importlib.import_module(f"replay_buffer.{model.name}")

        # iterate over all attributes in the module
        for subclass in dir(module):
            buffer = getattr(module, subclass)

            # check if the attribute is a subclass of AbstractReplayBuffer and not the base class itself
            if (
                isinstance(buffer, type)
                and issubclass(buffer, AbstractReplayBuffer)
                and buffer is not AbstractReplayBuffer
            ):
                REPLAY_BUFFER_REGISTRY[model.name.upper()] = buffer


fill_agent_registry_dynamically()


def init_replay_buffer(config:ReplayBufferConfig) -> AbstractReplayBuffer:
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
        agent_class = REPLAY_BUFFER_REGISTRY[mode]
    except KeyError:
        raise ValueError(
            f"Agent mode '{mode}' is not recognized. Available agents: {list(REPLAY_BUFFER_REGISTRY.keys())}"
        )
    return agent_class(buffer_size=buffer_size, **kwargs)


if __name__ == "__main__":

    print(REPLAY_BUFFER_REGISTRY)
