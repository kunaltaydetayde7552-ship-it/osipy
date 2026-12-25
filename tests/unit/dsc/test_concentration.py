"""Unit tests for DSC signal-to-concentration conversion."""

import numpy as np
import pytest

from osipy.common.exceptions import DataValidationError
from osipy.common.fitting import LMFitterConfig
from osipy.dsc.concentration import (
    delta_r2_to_concentration,
    gamma_variate_fit,
    signal_to_delta_r2,
)


class TestSignalToDeltaR2:
    """Tests for signal to ΔR2* conversion."""

    def test_basic_conversion(self) -> None:
        """Test basic signal to ΔR2* conversion."""
        te = 30.0  # ms
        n_timepoints = 60

        # Create synthetic signal with bolus passage
        baseline_signal = 1000.0
        signal = np.ones(n_timepoints) * baseline_signal

        # Simulate signal drop during bolus
        for i in range(15, 40):
            # Gaussian-like signal drop
            t_rel = (i - 25) / 5
            signal[i] = baseline_signal * np.exp(-np.exp(-(t_rel**2)) * 0.5)

        delta_r2 = signal_to_delta_r2(signal, te, baseline_frames=10)

        assert delta_r2.shape == signal.shape
        # Baseline should be ~0
        assert np.allclose(delta_r2[:10], 0, atol=0.1)
        # Peak should be positive (signal drop -> positive ΔR2*)
        assert np.max(delta_r2) > 0

    def test_4d_data(self) -> None:
        """Test conversion on 4D data."""
        te = 25.0
        shape = (4, 4, 2, 50)

        signal = np.random.rand(*shape) * 500 + 500
        # Add signal drop
        signal[..., 15:30] *= 0.7

        delta_r2 = signal_to_delta_r2(signal, te, baseline_frames=10)

        assert delta_r2.shape == shape
        assert np.all(np.isfinite(delta_r2))

    def test_custom_baseline_indices(self) -> None:
        """Test with custom baseline indices."""
        te = 30.0
        signal = np.random.rand(50) * 800 + 200

        baseline_idx = np.array([5, 6, 7, 8, 9])
        delta_r2 = signal_to_delta_r2(signal, te, baseline_indices=baseline_idx)

        assert delta_r2.shape == signal.shape

    def test_invalid_te_raises(self) -> None:
        """Test that invalid TE raises error."""
        signal = np.random.rand(30)

        with pytest.raises(DataValidationError):
            signal_to_delta_r2(signal, te=-5.0)


class TestDeltaR2ToConcentration:
    """Tests for ΔR2* to concentration conversion."""

    def test_basic_conversion(self) -> None:
        """Test basic ΔR2* to concentration."""
        delta_r2 = np.array([0, 5, 10, 8, 3, 1])  # s⁻¹
        r2_star = 32.0  # s⁻¹ mM⁻¹

        concentration = delta_r2_to_concentration(delta_r2, r2_star)

        expected = delta_r2 / r2_star
        assert np.allclose(concentration, expected)

    def test_field_strength_scaling(self) -> None:
        """Test relaxivity scaling with field strength."""
        delta_r2 = np.ones(10) * 10  # s⁻¹
        r2_star = 32.0

        conc_1_5T = delta_r2_to_concentration(delta_r2, r2_star, field_strength=1.5)
        conc_3T = delta_r2_to_concentration(delta_r2, r2_star, field_strength=3.0)

        # Higher field = higher relaxivity = lower apparent concentration
        assert np.all(conc_3T < conc_1_5T)

    def test_4d_data(self) -> None:
        """Test conversion on 4D data."""
        shape = (8, 8, 4, 40)
        delta_r2 = np.random.rand(*shape) * 15

        concentration = delta_r2_to_concentration(delta_r2)

        assert concentration.shape == shape
        assert np.all(concentration >= 0)


class TestGammaVariateFit:
    """Tests for registry-configured gamma-variate fitting."""

    @staticmethod
    def _curve() -> tuple[np.ndarray, np.ndarray]:
        time = np.linspace(0.0, 50.0, 101)
        relative_time = np.maximum(time - 4.3, 0.0)
        concentration = 2.7 * relative_time**2.4 * np.exp(
            -relative_time / 5.8
        ) + 0.03 * np.sin(time * 0.91)
        return concentration, time

    def test_explicit_config_preserves_default_fit(self) -> None:
        """The default fitter config retains the existing default result."""
        concentration, time = self._curve()

        default_fit, default_params = gamma_variate_fit(concentration, time)
        configured_fit, configured_params = gamma_variate_fit(
            concentration, time, fitter=LMFitterConfig()
        )

        assert np.allclose(configured_fit, default_fit)
        assert configured_params == default_params

    def test_non_default_fitter_config_changes_fit(self) -> None:
        """A caller's fitter options reach the gamma-variate fit."""
        concentration, time = self._curve()

        limited_fit, _ = gamma_variate_fit(
            concentration,
            time,
            fitter=LMFitterConfig(max_iterations=1, tolerance=1e-6),
        )
        converged_fit, _ = gamma_variate_fit(
            concentration,
            time,
            fitter=LMFitterConfig(max_iterations=120, tolerance=1e-8),
        )

        assert not np.allclose(limited_fit, converged_fit)

    def test_unknown_fitter_is_not_hidden_as_fit_failure(self) -> None:
        """A registry selection error is raised instead of returning fallback data."""
        concentration, time = self._curve()

        with pytest.raises(DataValidationError, match="Unknown fitter"):
            gamma_variate_fit(concentration, time, fitter="missing_fitter")
