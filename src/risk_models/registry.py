"""
@fileoverview: Registry for risk distortion functions.
@description: Provides a decorator-based registration system for risk distortion classes,
allowing new distortions to be added without modifying existing code.
"""

from typing import Type
from risk_models.base import BaseRiskDistortion


# Global registry mapping distortion names to their classes
RISK_DISTORTION_REGISTRY: dict[str, Type[BaseRiskDistortion]] = {}


def register_risk_distortion(name: str):
    """Decorator to register a risk distortion class.

    Usage:
        @register_risk_distortion("my_distortion")
        class MyDistortion(BaseRiskDistortion):
            ...

    Args:
        name: The string identifier for this distortion (e.g., "power", "cvar").

    Returns:
        Decorator function that registers the class.

    Raises:
        ValueError: If a distortion with the same name is already registered.
    """
    def decorator(cls: Type[BaseRiskDistortion]) -> Type[BaseRiskDistortion]:
        if name in RISK_DISTORTION_REGISTRY:
            raise ValueError(f"Risk distortion '{name}' is already registered.")
        RISK_DISTORTION_REGISTRY[name] = cls
        return cls
    return decorator


def get_risk_distortion(name: str) -> BaseRiskDistortion:
    """Get an instance of a registered risk distortion.

    Args:
        name: The registered name of the distortion.

    Returns:
        An instance of the distortion class.

    Raises:
        ValueError: If the distortion name is not registered.
    """
    if name not in RISK_DISTORTION_REGISTRY:
        available = list(RISK_DISTORTION_REGISTRY.keys())
        raise ValueError(
            f"Unknown risk distortion '{name}'. Available: {available}"
        )
    return RISK_DISTORTION_REGISTRY[name]()


def available_distortions() -> list[str]:
    """Return a list of all registered distortion names.

    Returns:
        List of registered distortion names (e.g., ["neutral", "power", "cvar", "wang"]).
    """
    return list(RISK_DISTORTION_REGISTRY.keys())
