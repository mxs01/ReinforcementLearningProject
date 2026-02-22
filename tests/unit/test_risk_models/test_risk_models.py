"""
Unit tests for the risk_models module.

Tests the registry, base class, and all built-in distortion implementations.
"""

import pytest
import torch
from scipy import stats

from risk_models import (
    BaseRiskDistortion,
    get_risk_distortion,
    available_distortions,
    RISK_DISTORTION_REGISTRY,
)
from risk_models.neutral import NeutralDistortion
from risk_models.power import PowerDistortion
from risk_models.cvar import CVaRDistortion
from risk_models.wang import WangDistortion


class TestRegistry:
    """Tests for the risk distortion registry."""

    def test_all_built_in_distortions_registered(self) -> None:
        """All built-in distortions should be in the registry."""
        expected = {"neutral", "power", "cvar", "wang"}
        actual = set(available_distortions())
        assert expected <= actual, f"Missing distortions: {expected - actual}"

    def test_available_distortions_returns_list(self) -> None:
        """available_distortions() should return a list."""
        result = available_distortions()
        assert isinstance(result, list)
        assert len(result) >= 4

    def test_get_risk_distortion_returns_instance(self) -> None:
        """get_risk_distortion() should return a BaseRiskDistortion instance."""
        for name in available_distortions():
            instance = get_risk_distortion(name)
            assert isinstance(instance, BaseRiskDistortion), f"{name} is not a BaseRiskDistortion"

    def test_get_risk_distortion_unknown_raises(self) -> None:
        """Unknown distortion name should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown risk distortion"):
            get_risk_distortion("nonexistent_distortion")

    def test_registry_is_dict(self) -> None:
        """RISK_DISTORTION_REGISTRY should be a dict."""
        assert isinstance(RISK_DISTORTION_REGISTRY, dict)

    def test_get_risk_distortion_returns_new_instance_each_time(self) -> None:
        """Each call to get_risk_distortion should return a new instance."""
        inst1 = get_risk_distortion("neutral")
        inst2 = get_risk_distortion("neutral")
        assert inst1 is not inst2


class TestBaseRiskDistortion:
    """Tests for the BaseRiskDistortion ABC."""

    def test_cannot_instantiate_base_class(self) -> None:
        """BaseRiskDistortion is abstract and cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseRiskDistortion()  # type: ignore

    def test_subclass_must_implement_neutral_param(self) -> None:
        """Subclasses must implement neutral_param property."""
        class IncompleteDistortion(BaseRiskDistortion):
            def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
                return torch.ones_like(tau)
        
        with pytest.raises(TypeError):
            IncompleteDistortion()

    def test_subclass_must_implement_compute_weights(self) -> None:
        """Subclasses must implement compute_weights method."""
        class IncompleteDistortion(BaseRiskDistortion):
            @property
            def neutral_param(self) -> float:
                return 1.0
        
        with pytest.raises(TypeError):
            IncompleteDistortion()


class TestNeutralDistortion:
    """Tests for the NeutralDistortion class."""

    @pytest.fixture
    def distortion(self) -> NeutralDistortion:
        return NeutralDistortion()

    @pytest.fixture
    def tau_32(self) -> torch.Tensor:
        """Standard 32-quantile tau values (midpoints)."""
        N = 32
        return torch.arange(0.5 / N, 1.0, 1.0 / N).unsqueeze(0)

    def test_neutral_param_is_one(self, distortion: NeutralDistortion) -> None:
        """Neutral distortion's neutral_param should be 1.0."""
        assert distortion.neutral_param == 1.0

    def test_weights_are_uniform(self, distortion: NeutralDistortion, tau_32: torch.Tensor) -> None:
        """Neutral weights should be uniform 1/N."""
        N = tau_32.shape[1]
        weights = distortion.compute_weights(tau_32, 1.0)
        expected = torch.ones(1, N) / N
        torch.testing.assert_close(weights, expected)

    def test_weights_sum_to_one(self, distortion: NeutralDistortion, tau_32: torch.Tensor) -> None:
        """Weights should sum to 1."""
        weights = distortion.compute_weights(tau_32, 1.0)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))

    def test_risk_param_ignored(self, distortion: NeutralDistortion, tau_32: torch.Tensor) -> None:
        """Neutral distortion should ignore the param value."""
        w1 = distortion.compute_weights(tau_32, 1.0)
        w2 = distortion.compute_weights(tau_32, 999.0)
        torch.testing.assert_close(w1, w2)

    def test_weights_shape(self, distortion: NeutralDistortion, tau_32: torch.Tensor) -> None:
        """Weights should have same shape as input tau."""
        weights = distortion.compute_weights(tau_32, 1.0)
        assert weights.shape == tau_32.shape


class TestPowerDistortion:
    """Tests for the PowerDistortion class."""

    @pytest.fixture
    def distortion(self) -> PowerDistortion:
        return PowerDistortion()

    @pytest.fixture
    def tau_32(self) -> torch.Tensor:
        N = 32
        return torch.arange(0.5 / N, 1.0, 1.0 / N).unsqueeze(0)

    def test_neutral_param_is_one(self, distortion: PowerDistortion) -> None:
        """Power distortion's neutral_param should be 1.0."""
        assert distortion.neutral_param == 1.0

    def test_weights_sum_to_one(self, distortion: PowerDistortion, tau_32: torch.Tensor) -> None:
        """Weights should sum to 1."""
        weights = distortion.compute_weights(tau_32, 2.0)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))

    def test_eta_one_is_uniform(self, distortion: PowerDistortion, tau_32: torch.Tensor) -> None:
        """Power with eta=1 should produce uniform weights."""
        N = tau_32.shape[1]
        weights = distortion.compute_weights(tau_32, 1.0)
        expected = torch.ones(1, N) / N
        torch.testing.assert_close(weights, expected, atol=1e-6, rtol=1e-5)

    def test_eta_greater_than_one_overweights_upper(self, distortion: PowerDistortion, tau_32: torch.Tensor) -> None:
        """With eta > 1 (risk-seeking), upper quantiles should have more weight."""
        weights = distortion.compute_weights(tau_32, 2.0).squeeze(0)
        N = weights.shape[0]
        lower_half = weights[: N // 2].sum()
        upper_half = weights[N // 2 :].sum()
        assert upper_half > lower_half

    def test_eta_less_than_one_overweights_lower(self, distortion: PowerDistortion, tau_32: torch.Tensor) -> None:
        """With eta < 1 (risk-averse), lower quantiles should have more weight."""
        weights = distortion.compute_weights(tau_32, 0.5).squeeze(0)
        N = weights.shape[0]
        lower_half = weights[: N // 2].sum()
        upper_half = weights[N // 2 :].sum()
        assert lower_half > upper_half

    def test_weights_monotonically_increase_for_eta_gt_one(self, distortion: PowerDistortion, tau_32: torch.Tensor) -> None:
        """With eta > 1, weights should increase from lower to upper quantiles."""
        weights = distortion.compute_weights(tau_32, 2.0).squeeze(0)
        for i in range(len(weights) - 1):
            assert weights[i + 1] >= weights[i] - 1e-7

    def test_weights_all_positive(self, distortion: PowerDistortion, tau_32: torch.Tensor) -> None:
        """All power weights should be positive."""
        weights = distortion.compute_weights(tau_32, 2.0)
        assert torch.all(weights > 0)


class TestCVaRDistortion:
    """Tests for the CVaRDistortion class."""

    @pytest.fixture
    def distortion(self) -> CVaRDistortion:
        return CVaRDistortion()

    @pytest.fixture
    def tau_8(self) -> torch.Tensor:
        """8-quantile tau for easier CVaR testing."""
        N = 8
        return torch.arange(0.5 / N, 1.0, 1.0 / N).unsqueeze(0)

    @pytest.fixture
    def tau_32(self) -> torch.Tensor:
        N = 32
        return torch.arange(0.5 / N, 1.0, 1.0 / N).unsqueeze(0)

    def test_neutral_param_is_one(self, distortion: CVaRDistortion) -> None:
        """CVaR distortion's neutral_param should be 1.0."""
        assert distortion.neutral_param == 1.0

    def test_weights_sum_to_one(self, distortion: CVaRDistortion, tau_32: torch.Tensor) -> None:
        """Weights should sum to 1."""
        weights = distortion.compute_weights(tau_32, 0.5)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))

    def test_alpha_one_is_uniform(self, distortion: CVaRDistortion, tau_32: torch.Tensor) -> None:
        """CVaR with alpha=1 should include all quantiles (uniform)."""
        N = tau_32.shape[1]
        weights = distortion.compute_weights(tau_32, 1.0)
        expected = torch.ones(1, N) / N
        torch.testing.assert_close(weights, expected)

    def test_alpha_half_masks_lower_half(self, distortion: CVaRDistortion, tau_8: torch.Tensor) -> None:
        """CVaR with alpha=0.5 should zero out lower quantiles."""
        weights = distortion.compute_weights(tau_8, 0.5).squeeze(0)
        N = weights.shape[0]
        lower_half = weights[: N // 2]
        upper_half = weights[N // 2 :]
        # Lower quantiles (tau < 0.5) should be masked
        assert lower_half.sum().item() == 0.0
        assert upper_half.sum().item() > 0.0

    def test_active_weights_are_equal(self, distortion: CVaRDistortion, tau_8: torch.Tensor) -> None:
        """Active CVaR weights should be uniform over the top-alpha subset."""
        weights = distortion.compute_weights(tau_8, 0.5).squeeze(0)
        active = weights[weights > 0]
        torch.testing.assert_close(active, torch.ones_like(active) * active[0])

    def test_alpha_small_concentrates_on_top(self, distortion: CVaRDistortion, tau_32: torch.Tensor) -> None:
        """Very small alpha should only weight the topmost quantiles."""
        weights = distortion.compute_weights(tau_32, 0.1).squeeze(0)
        # Only ~10% of quantiles should have non-zero weight
        num_active = (weights > 0).sum().item()
        assert num_active < 8, f"Expected < 8 active quantiles for alpha=0.1, got {num_active}"


class TestWangDistortion:
    """Tests for the WangDistortion class."""

    @pytest.fixture
    def distortion(self) -> WangDistortion:
        return WangDistortion()

    @pytest.fixture
    def tau_32(self) -> torch.Tensor:
        N = 32
        return torch.arange(0.5 / N, 1.0, 1.0 / N).unsqueeze(0)

    def test_neutral_param_is_zero(self, distortion: WangDistortion) -> None:
        """Wang distortion's neutral_param should be 0.0."""
        assert distortion.neutral_param == 0.0

    def test_weights_sum_to_one(self, distortion: WangDistortion, tau_32: torch.Tensor) -> None:
        """Weights should sum to 1."""
        weights = distortion.compute_weights(tau_32, 0.5)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))

    def test_beta_zero_is_uniform(self, distortion: WangDistortion, tau_32: torch.Tensor) -> None:
        """Wang with beta=0 should produce uniform weights."""
        N = tau_32.shape[1]
        weights = distortion.compute_weights(tau_32, 0.0)
        expected = torch.ones(1, N) / N
        torch.testing.assert_close(weights, expected, atol=1e-5, rtol=1e-4)

    def test_positive_beta_overweights_upper(self, distortion: WangDistortion, tau_32: torch.Tensor) -> None:
        """With beta > 0 (risk-seeking), upper quantiles should have more weight."""
        weights = distortion.compute_weights(tau_32, 0.5).squeeze(0)
        N = weights.shape[0]
        lower_half = weights[: N // 2].sum()
        upper_half = weights[N // 2 :].sum()
        assert upper_half > lower_half

    def test_negative_beta_overweights_lower(self, distortion: WangDistortion, tau_32: torch.Tensor) -> None:
        """With beta < 0 (risk-averse), lower quantiles should have more weight."""
        weights = distortion.compute_weights(tau_32, -0.5).squeeze(0)
        N = weights.shape[0]
        lower_half = weights[: N // 2].sum()
        upper_half = weights[N // 2 :].sum()
        assert lower_half > upper_half

    def test_all_weights_positive(self, distortion: WangDistortion, tau_32: torch.Tensor) -> None:
        """Wang weights should all be positive (smooth transform)."""
        weights = distortion.compute_weights(tau_32, 0.5)
        assert torch.all(weights > 0)

    def test_wang_formula_correctness(self, distortion: WangDistortion) -> None:
        """Verify Wang transform formula: g(tau) = Phi(Phi^-1(tau) - beta)."""
        beta = 0.5
        N = 8
        tau = torch.arange(0.5 / N, 1.0, 1.0 / N).unsqueeze(0)
        
        # Compute expected weights using scipy, matching the implementation
        # Note: Implementation uses g(τ) = Φ(Φ⁻¹(τ) - β)
        boundaries = torch.linspace(1e-6, 1.0 - 1e-6, N + 1)
        g_boundaries = torch.tensor([
            stats.norm.cdf(stats.norm.ppf(float(t)) - beta)
            for t in boundaries
        ])
        expected_weights = (g_boundaries[1:] - g_boundaries[:-1]).unsqueeze(0)
        expected_weights = expected_weights / expected_weights.sum()
        
        actual_weights = distortion.compute_weights(tau, beta)
        torch.testing.assert_close(actual_weights, expected_weights.float(), atol=1e-5, rtol=1e-4)


class TestCustomDistortion:
    """Tests for adding custom distortions via the registry."""

    def test_register_custom_distortion(self) -> None:
        """Custom distortions can be registered and retrieved."""
        from risk_models.registry import register_risk_distortion
        
        @register_risk_distortion("test_custom")
        class TestCustomDistortion(BaseRiskDistortion):
            @property
            def neutral_param(self) -> float:
                return 42.0
            
            def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
                return torch.ones_like(tau) / tau.shape[1]
        
        assert "test_custom" in available_distortions()
        instance = get_risk_distortion("test_custom")
        assert instance.neutral_param == 42.0
        
        # Clean up
        del RISK_DISTORTION_REGISTRY["test_custom"]

    def test_duplicate_registration_raises(self) -> None:
        """Registering with the same name should raise ValueError."""
        from risk_models.registry import register_risk_distortion
        
        @register_risk_distortion("test_duplicate")
        class First(BaseRiskDistortion):
            @property
            def neutral_param(self) -> float:
                return 1.0
            
            def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
                return torch.ones_like(tau)
        
        with pytest.raises(ValueError, match="already registered"):
            @register_risk_distortion("test_duplicate")
            class Second(BaseRiskDistortion):
                @property
                def neutral_param(self) -> float:
                    return 2.0
                
                def compute_weights(self, tau: torch.Tensor, param: float) -> torch.Tensor:
                    return torch.zeros_like(tau)
        
        # Clean up
        del RISK_DISTORTION_REGISTRY["test_duplicate"]
