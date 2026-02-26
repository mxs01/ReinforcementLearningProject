"""
@fileoverview: Abstract base class for risk distortion functions.
@description: Risk distortion functions transform the quantile weights used in the actor
objective of Distributional SAC, enabling risk-sensitive policy optimization.
"""

from abc import ABC, abstractmethod
import torch


class BaseRiskDistortion(ABC):
    """Abstract base class for risk distortion functions.

    Risk distortion functions transform the quantile weights used in the actor
    objective of Distributional SAC, enabling risk-sensitive policy optimization.

    To implement a new risk distortion:
        1. Create a new file in src/risk_models/ (e.g., my_distortion.py)
        2. Subclass BaseRiskDistortion
        3. Implement `neutral_param` property and `compute_weights` method
        4. Decorate with @register_risk_distortion("my_distortion")

    Example:
        @register_risk_distortion("cpw")
        class CPWDistortion(BaseRiskDistortion):
            @property
            def neutral_param(self) -> float:
                return 0.65

            def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
                # CPW implementation
                ...
    """

    @property
    @abstractmethod
    def neutral_param(self) -> float:
        """The parameter value that produces risk-neutral (uniform) weights.

        When the distortion parameter equals this value, the distortion should
        behave as an identity transform, producing uniform quantile weights
        equivalent to standard expected value optimization.

        Returns:
            float: The neutral parameter value for this distortion.
        """
        pass

    @abstractmethod
    def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
        """Compute normalized quantile weights for the given distortion parameter.

        The weights are used in the actor objective to compute a risk-distorted
        expectation over the quantile Q-values. The critic always learns the
        undistorted return distribution.

        Args:
            tau: Quantile midpoints of shape [1, num_quantiles].
                 Values are in (0, 1), typically (2*i + 1) / (2*N) for i in [0, N-1].
            param: Distortion parameter. Interpretation depends on the specific
                   distortion function (e.g., eta for power, alpha for CVaR).

        Returns:
            Normalized quantile weights of shape [1, num_quantiles] that sum to 1.
        """
        pass
