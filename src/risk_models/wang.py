"""
@fileoverview: Wang transform risk distortion.
@description: Implements g(τ) = Φ(Φ⁻¹(τ) - β) Wang transform for risk-sensitive policy optimization.
"""

import torch
from risk_models.base import BaseRiskDistortion
from risk_models.registry import register_risk_distortion


@register_risk_distortion("wang")
class WangDistortion(BaseRiskDistortion):
    """Wang transform: g(τ) = Φ(Φ⁻¹(τ) - β).

    The Wang transform applies a shift in the standard normal space:
    - β = 0: Risk-neutral (identity transform, uniform weights)
    - β > 0: Shifts CDF rightward → overweights upper tail (risk-seeking)
    - β < 0: Shifts CDF leftward → overweights lower tail (risk-averse)

    This distortion is smooth and produces positive weights for all quantiles,
    unlike CVaR which uses hard masking.
    """

    @property
    def neutral_param(self) -> float:
        """β = 0.0 produces uniform weights (risk-neutral)."""
        return 0.0

    def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
        """Compute Wang-distorted quantile weights.

        Args:
            tau: Quantile midpoints of shape [1, num_quantiles].
            param: Beta shift parameter. Values > 0 are risk-seeking.

        Returns:
            Normalized weights of shape [1, num_quantiles] summing to 1.
        """
        beta = param
        normal = torch.distributions.Normal(0, 1)
        # Clamp boundaries slightly away from 0 and 1 to avoid infinite values in icdf
        boundaries = torch.linspace(1e-6, 1.0 - 1e-6, tau.shape[1] + 1, device=tau.device)
        g = normal.cdf(normal.icdf(boundaries) - beta)
        weights = (g[1:] - g[:-1]).unsqueeze(0)  # [1, N]
        return weights / weights.sum()
