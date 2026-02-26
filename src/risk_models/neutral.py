"""
@fileoverview: Neutral (identity) risk distortion.
@description: Produces uniform quantile weights, corresponding to risk-neutral
expected value optimization.
"""

import torch
from risk_models.base import BaseRiskDistortion
from risk_models.registry import register_risk_distortion


@register_risk_distortion("neutral")
class NeutralDistortion(BaseRiskDistortion):
    """Neutral distortion: g(τ) = τ.

    This is the identity distortion that produces uniform quantile weights,
    corresponding to risk-neutral expected value optimization. All quantiles
    receive equal weight 1/N.
    """

    @property
    def neutral_param(self) -> float:
        """Neutral parameter (unused, returns 1.0 for consistency)."""
        return 1.0

    def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
        """Compute uniform quantile weights.

        Args:
            tau: Quantile midpoints of shape [1, num_quantiles].
            param: Ignored for neutral distortion.

        Returns:
            Uniform weights of shape [1, num_quantiles] summing to 1.
        """
        num_quantiles = tau.shape[1]
        return torch.ones_like(tau) / num_quantiles
