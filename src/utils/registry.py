"""
@fileoverview: Registry with decorator registration, necessary because replay buffer and rolout buffer don't share the same base class.
@description: This module provides an generic and high level registry implementation to allow for unified decorators with the same syntax for different types of objects. It is used for both replay buffers and rollout buffers, which don't share the same base class, but should have the same decorator syntax for registration.
"""

from __future__ import annotations

from typing import Callable, Generic, Iterator, Optional, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str) -> None:
        """Initialize a new registry.
        Args:
            name (str): Name of the registry (e.g., "replay_buffers").
        """
        self._name = name
        self._registry: dict[str, type[T]] = {}

    @property
    def name(self) -> str:
        """Getter for the name of the registry

        Returns:
            str: Name of the registry
        """
        return self._name

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Main hook function to register a decorator.

        Args:
            name (str): The name to register the class under.

        Returns:
            Callable[[type[T]], type[T]]: A decorator that registers the class and returns it unchanged.
        """

        def decorator(cls: type[T]) -> type[T]:
            """Generic decorator call, to allow for T as cls return object.

            Args:
                cls (type[T]): cls which the decorator should register.

            Raises:
                ValueError: If a class is already registered under the given name.

            Returns:
                type[T]: The registered class.
            """
            if name in self._registry:
                existing = self._registry[name]
                raise ValueError(f"Cannot register {cls.__name__} as '{name}' in {self._name}: '{name}' is already registered to {existing.__name__}")
            self._registry[name] = cls
            return cls

        return decorator

    def __getitem__(self, name: str) -> type[T]:
        """Simple getter function, to retrieve an object from the registry

        Args:
            name (str): Name of the registry

        Raises:
            KeyError: if the class does not exist

        Returns:
            type[T]: Instance of the registered object.
        """
        if name not in self._registry:
            available = ", ".join(sorted(self._registry.keys())) or "(none)"
            raise KeyError(f"'{name}' is not registered in {self._name}. Available: {available}")
        return self._registry[name]

    def __contains__(self, name: str) -> bool:
        """Simple contains function, to check if a name is registered in the registry

        Args:
            name (str): The name to check.

        Returns:
            bool: True if the name is registered, False otherwise.
        """
        return name in self._registry

    def __iter__(self) -> Iterator[str]:
        """Simple iterator to iterate over registered objects in the registry.

        Returns:
            Iterator[str]: Iterator over registered names.
        """
        return iter(self._registry)

    def __len__(self) -> int:
        """Length of the elements in the registry

        Returns:
            int: number of registered objects in the registry
        """
        return len(self._registry)

    def available(self) -> list[str]:
        """Utility method to get the available objects in the registry.

        Returns:
            list[str]: names sorted alphabetically
        """
        return sorted(self._registry.keys())

    def items(self) -> Iterator[tuple[str, type[T]]]:
        """Utility iterator, which internally uses dict items method

        Yields:
            Iterator[tuple[str, type[T]]]: key, values of registry dict in form of an iterator
        """
        yield from self._registry.items()

    def get(self, name: str, default: Optional[type[T]] = None) -> type[T] | None:
        """Simple generic getter to extract values from registry.

        Args:
            name (str): Name of the object in the registry.
            default (Optional[type[T]]): Default if element not found. Defaults to None.

        Returns:
            type[T] | None: The registered class or the default value.
        """
        return self._registry.get(name, default)
