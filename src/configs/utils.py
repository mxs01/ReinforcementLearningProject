"""
Utility functions for creating agent configurations from CLI arguments.

This module provides:
- dataclass_from_dict(): Create dataclass instances from dicts, using only matching fields
- add_dataclass_arguments(): Auto-generate argparse arguments from dataclass fields
- create_agent_config(): Factory for creating agent configs
"""

from argparse import ArgumentParser
from dataclasses import fields, MISSING
from typing import Any, Type, TypeVar, get_origin, get_args, Union
import logging

from configs.agents import (
    AgentConfig,
    DistributionalSACAgentConfig,
    SACAgentConfig,
    TD3AgentConfig,
    A_TD3AgentConfig,
    PPOAgentConfig,
)

T = TypeVar("T")

# Registry mapping agent type strings to their config classes
AGENT_CONFIG_MAP: dict[str, Type[AgentConfig]] = {
    "SAC": SACAgentConfig,
    "TD3": TD3AgentConfig,
    "A_TD3": A_TD3AgentConfig,
    "DISTRIBUTIONAL_SAC": DistributionalSACAgentConfig,
    "PPO": PPOAgentConfig,
}


def dataclass_from_dict(cls: Type[T], data: dict[str, Any]) -> T:
    """Create a dataclass instance using only fields defined in the class.

    Automatically extracts matching fields from the data dict and ignores the rest.
    This eliminates the need for manual pop() calls to filter out irrelevant arguments.

    Args:
        cls: The dataclass type to instantiate.
        data: Dictionary containing potential field values.

    Returns:
        An instance of cls with fields populated from data.

    Raises:
        TypeError: If required fields are missing from data.

    Example:
        >>> @dataclass
        ... class Config:
        ...     a: int
        ...     b: str = "default"
        >>> dataclass_from_dict(Config, {"a": 1, "b": "hello", "c": "ignored"})
        Config(a=1, b='hello')
    """
    valid_field_names = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in data.items() if k in valid_field_names}
    return cls(**filtered)


def _get_base_type(type_hint: Any) -> type:  # noqa: ANN401
    """Extract the base type from a type hint, handling Optional and Union types.

    Args:
        type_hint: A type annotation (e.g., int, Optional[float], list[int])

    Returns:
        The base type suitable for argparse (e.g., int, float, None for complex types)
    """
    origin = get_origin(type_hint)

    # Handle Optional[X] which is Union[X, None]
    if origin is Union:
        args = get_args(type_hint)
        # Filter out NoneType
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            return _get_base_type(non_none_args[0])
        return None  # Complex union, can't determine single type

    # Handle list[X], etc. - return None to skip type= in argparse
    if origin is not None:
        return None

    return type_hint


def add_dataclass_arguments(
    parser: ArgumentParser,
    config_cls: Type,
    exclude: set[str] | None = None,
    prefix: str = "",
) -> None:
    """Auto-generate argparse arguments from dataclass fields.

    For each field in the dataclass:
    - Uses field type for argument type
    - Uses field default for default value
    - Uses field.metadata["help"] for help text (falls back to "(no description)")
    - Uses field.metadata["choices"] for argument choices (if provided)
    - Handles bool fields as --flag (store_true) / --no_flag (store_false)
    - Handles list fields with nargs="+"
    - Skips fields with complex types that can't be parsed from CLI

    Args:
        parser: The ArgumentParser (or subparser) to add arguments to.
        config_cls: The dataclass type to extract fields from.
        exclude: Set of field names to skip (e.g., {"agent", "replay_buffer"}).
        prefix: Optional prefix for argument names (e.g., "agent_" -> --agent_policy_lr).

    Example:
        >>> parser = ArgumentParser()
        >>> add_dataclass_arguments(parser, SACAgentConfig, exclude={"agent_mode"})
    """
    exclude = exclude or set()

    for f in fields(config_cls):
        if f.name in exclude:
            continue

        arg_name = f"--{prefix}{f.name}"
        help_text = f.metadata.get("help", "(no description)")
        choices = f.metadata.get("choices", None)

        # Support callable choices (for lazy evaluation to avoid circular imports)
        if callable(choices):
            choices = choices()

        # Get default value
        if f.default is not MISSING:
            default = f.default
        elif f.default_factory is not MISSING:
            default = f.default_factory()
        else:
            default = None  # Required field

        # Determine base type
        base_type = _get_base_type(f.type)

        # Handle boolean fields specially
        if base_type == bool:
            # Only add if not already present (avoid duplicates from inheritance)
            if arg_name not in [a.option_strings[0] for a in parser._actions if a.option_strings]:
                parser.add_argument(
                    arg_name,
                    action="store_true",
                    default=default if default is not None else False,
                    help=help_text,
                )
                # Add --no_<name> variant to allow disabling
                no_arg_name = f"--no_{prefix}{f.name}"
                parser.add_argument(
                    no_arg_name,
                    action="store_false",
                    dest=f"{prefix}{f.name}" if prefix else f.name,
                    help=f"Disable {f.name}",
                )
        # Handle list fields
        elif get_origin(f.type) is list:
            inner_args = get_args(f.type)
            inner_type = inner_args[0] if inner_args else str
            if arg_name not in [a.option_strings[0] for a in parser._actions if a.option_strings]:
                parser.add_argument(
                    arg_name,
                    type=inner_type,
                    nargs="+",
                    default=default,
                    help=help_text,
                )
        # Handle simple types (int, float, str)
        elif base_type in (int, float, str):
            if arg_name not in [a.option_strings[0] for a in parser._actions if a.option_strings]:
                kwargs = {
                    "type": base_type,
                    "default": default,
                    "help": help_text,
                }
                if choices is not None:
                    kwargs["choices"] = choices
                parser.add_argument(arg_name, **kwargs)
        # Handle Optional[simple_type]
        elif base_type is None and get_origin(f.type) is Union:
            # Try to get the non-None type
            args = get_args(f.type)
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1 and non_none[0] in (int, float, str):
                if arg_name not in [a.option_strings[0] for a in parser._actions if a.option_strings]:
                    kwargs = {
                        "type": non_none[0],
                        "default": default,
                        "help": help_text,
                    }
                    if choices is not None:
                        kwargs["choices"] = choices
                    parser.add_argument(arg_name, **kwargs)
        # Skip complex types that can't be parsed from CLI
        else:
            logging.debug(
                f"Skipping field '{f.name}' with complex type {f.type}")


def create_agent_config(agent_type: str, args: dict[str, Any]) -> AgentConfig:
    """Factory method to create agent configurations from a dictionary of arguments.

    Uses dataclass_from_dict() to automatically filter arguments to only those
    defined in the corresponding agent config class.

    Args:
        agent_type: Type of agent ("SAC", "TD3", "A_TD3", "DISTRIBUTIONAL_SAC", "PPO").
        args: Dictionary of arguments (typically from argparse).

    Returns:
        The appropriate AgentConfig subclass instance.

    Raises:
        ValueError: If agent_type is not recognized.

    Example:
        >>> args = {"policy_lr": 1e-4, "critic_lr": 3e-4, "gamma": 0.99, ...}
        >>> config = create_agent_config("SAC", args)
    """
    if agent_type not in AGENT_CONFIG_MAP:
        raise ValueError(
            f"Unsupported agent type: {agent_type}. "
            f"Available types: {list(AGENT_CONFIG_MAP.keys())}"
        )

    config_cls = AGENT_CONFIG_MAP[agent_type]

    # Handle special argument transformations
    args_copy = args.copy()

    # Transform --no_normalize_rewards flag to normalize_rewards=False
    if "no_normalize_rewards" in args_copy:
        args_copy["normalize_rewards"] = not args_copy.pop(
            "no_normalize_rewards")

    # Ensure agent_mode is set
    args_copy["agent_mode"] = agent_type

    # Create config using only fields defined in the dataclass
    return dataclass_from_dict(config_cls, args_copy)


def get_available_agents() -> list[str]:
    """Return list of available agent types.

    Returns:
        List of agent type strings that can be used with create_agent_config().
    """
    return list(AGENT_CONFIG_MAP.keys())
