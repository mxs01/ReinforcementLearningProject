"""
@fileoverview: Conditional Value-at-Risk (CVaR) distortion.
@description: Implements upper CVaR(alpha) distortion for risk-sensitive policy optimization.
"""

import torch
from risk_models.base import BaseRiskDistortion
from risk_models.registry import register_risk_distortion


@register_risk_distortion("cvar")
class CVaRDistortion(BaseRiskDistortion):
    """Upper CVaR(alpha) distortion: mean of top-alpha fraction of quantiles.

    Conditional Value-at-Risk focuses on a tail of the return distribution:
    - alpha = 1.0: Risk-neutral (all quantiles included with equal weight)
    - alpha < 1.0: Risk-seeking (only upper quantiles considered)

    This is the "upper" CVaR variant, focusing on the right tail (high returns).
    Lower quantiles are masked out (weight = 0), and remaining quantiles
    receive equal weight.
    """

    @property
    def neutral_param(self) -> float:
        """alpha = 1.0 includes all quantiles (risk-neutral)."""
        return 1.0

    def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
        """Compute CVaR-distorted quantile weights.

        Args:
            tau: Quantile midpoints of shape [1, num_quantiles].
            param: Alpha parameter in (0, 1]. Fraction of upper quantiles to keep.

        Returns:
            Normalized weights of shape [1, num_quantiles] summing to 1.
            Lower quantiles have weight 0, upper quantiles have equal weight.
        """
        alpha = float(max(min(param, 1.0), 1e-4))
        cutoff = 1.0 - alpha
        mask = (tau >= cutoff).float()
        # Safety: always keep at least the top quantile
        if mask.sum() == 0:
            mask[0, -1] = 1.0
        return mask / mask.sum()
