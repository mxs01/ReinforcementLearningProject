"""Generic Registry class for decorator-based registration of classes.

This module provides a reusable Registry pattern that can be used for any type
of registry (buffers, agents, risk models, etc.) with type-safe generics.

Example usage:
    from utils.registry import Registry
    from replay_buffer.base import AbstractReplayBuffer

    REPLAY_BUFFERS: Registry[AbstractReplayBuffer] = Registry("replay_buffers")

    @REPLAY_BUFFERS.register("STANDARD")
    class ReplayBuffer(AbstractReplayBuffer):
        ...

    # Access registered class
    buffer_cls = REPLAY_BUFFERS["STANDARD"]
    buffer = buffer_cls(buffer_size=1000)
"""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A generic registry for decorator-based class registration.

    Type Parameters:
        T: The base type that all registered classes must be compatible with.

    Attributes:
        name: Human-readable name for this registry (used in error messages).
    """

    def __init__(self, name: str) -> None:
        """Initialize a new registry.

        Args:
            name: Human-readable name for the registry (e.g., "replay_buffers").
        """
        self._name = name
        self._registry: dict[str, type[T]] = {}

    @property
    def name(self) -> str:
        """Human-readable name for this registry."""
        return self._name

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Decorator to register a class under the given name.

        Args:
            name: The key to register the class under (e.g., "STANDARD").

        Returns:
            A decorator that registers the class and returns it unchanged.

        Raises:
            ValueError: If a class is already registered under the given name.

        Example:
            @REPLAY_BUFFERS.register("STANDARD")
            class ReplayBuffer(AbstractReplayBuffer):
                ...
        """

        def decorator(cls: type[T]) -> type[T]:
            if name in self._registry:
                existing = self._registry[name]
                raise ValueError(
                    f"Cannot register {cls.__name__} as '{name}' in {self._name}: "
                    f"'{name}' is already registered to {existing.__name__}"
                )
            self._registry[name] = cls
            return cls

        return decorator

    def __getitem__(self, name: str) -> type[T]:
        """Get a registered class by name.

        Args:
            name: The key the class was registered under.

        Returns:
            The registered class.

        Raises:
            KeyError: If no class is registered under the given name.
        """
        if name not in self._registry:
            available = ", ".join(sorted(self._registry.keys())) or "(none)"
            raise KeyError(
                f"'{name}' is not registered in {self._name}. "
                f"Available: {available}"
            )
        return self._registry[name]

    def __contains__(self, name: str) -> bool:
        """Check if a name is registered.

        Args:
            name: The key to check.

        Returns:
            True if a class is registered under the given name.
        """
        return name in self._registry

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered names."""
        return iter(self._registry)

    def __len__(self) -> int:
        """Return the number of registered classes."""
        return len(self._registry)

    def available(self) -> list[str]:
        """Return a sorted list of all registered names.

        Returns:
            Sorted list of registered keys.
        """
        return sorted(self._registry.keys())

    def items(self) -> Iterator[tuple[str, type[T]]]:
        """Iterate over (name, class) pairs.

        Yields:
            Tuples of (registered_name, class).
        """
        yield from self._registry.items()

    def get(self, name: str, default: type[T] | None = None) -> type[T] | None:
        """Get a registered class by name, or return a default.

        Args:
            name: The key to look up.
            default: Value to return if name is not registered.

        Returns:
            The registered class, or the default value.
        """
        return self._registry.get(name, default)

    def __repr__(self) -> str:
        """Return a string representation of the registry."""
        return f"Registry(name={self._name!r}, entries={list(self._registry.keys())})"
