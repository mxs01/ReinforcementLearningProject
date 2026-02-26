"""
@fileoverview: Power risk distortion function.
@description: Implements g(τ) = τ^η power distortion for risk-sensitive policy optimization.
"""

import torch
from risk_models.base import BaseRiskDistortion
from risk_models.registry import register_risk_distortion


@register_risk_distortion("power")
class PowerDistortion(BaseRiskDistortion):
    """Power distortion: g(τ) = τ^η.

    The power distortion applies a power transformation to the quantile CDF:
    - η = 1: Risk-neutral (uniform weights, identity transform)
    - η > 1: Convex → overweights upper quantiles (risk-seeking)
    - η < 1: Concave → overweights lower quantiles (risk-averse)

    The distortion is computed by applying the power function to quantile
    boundaries and taking differences to get the weights.
    """

    @property
    def neutral_param(self) -> float:
        """η = 1.0 produces uniform weights (risk-neutral)."""
        return 1.0

    def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
        """Compute power-distorted quantile weights.

        Args:
            tau: Quantile midpoints of shape [1, num_quantiles].
            param: Power exponent η. Values > 1 are risk-seeking.

        Returns:
            Normalized weights of shape [1, num_quantiles] summing to 1.
        """
        eta = max(param, 1e-4)  # avoid division by zero
        boundaries = torch.linspace(0.0, 1.0, tau.shape[1] + 1, device=tau.device)
        g = boundaries.pow(eta)
        weights = (g[1:] - g[:-1]).unsqueeze(0)  # [1, N]
        return weights / weights.sum()
