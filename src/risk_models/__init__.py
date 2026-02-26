"""
@fileoverview: Risk distortion models for distributional reinforcement learning.
@description: This module provides risk distortion functions that transform quantile weights
for risk-sensitive policy optimization in Distributional SAC.

Usage:
    from risk_models import get_risk_distortion, available_distortions

    # Get a distortion instance
    distortion = get_risk_distortion("power")
    weights = distortion.compute_weights(tau, param=2.0)

    # List available distortions
    print(available_distortions())  # ['neutral', 'power', 'cvar', 'wang']

Adding new distortions:
    # In a new file, e.g., src/risk_models/cpw.py:
    from risk_models.base import BaseRiskDistortion
    from risk_models.registry import register_risk_distortion

    @register_risk_distortion("cpw")
    class CPWDistortion(BaseRiskDistortion):
        @property
        def neutral_param(self) -> float:
            return 0.65

        def compute_weights(self, tau, param):
            # CPW implementation
            ...

    # Then import in __init__.py:
    from risk_models import cpw
"""

from risk_models.base import BaseRiskDistortion
from risk_models.registry import (
    RISK_DISTORTION_REGISTRY,
    register_risk_distortion,
    get_risk_distortion,
    available_distortions,
)

# Auto-import all distortion modules to trigger registration
from risk_models import neutral, power, cvar, wang

__all__ = [
    "RISK_DISTORTION_REGISTRY",
    "BaseRiskDistortion",
    "available_distortions",
    "get_risk_distortion",
    "register_risk_distortion",
]
