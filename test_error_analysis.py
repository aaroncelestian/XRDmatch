#!/usr/bin/env python3
"""
Standard deviations on weight percents and on fingerprint line counts.

The composition tests are the delta method against a hand calculation. The
pattern tests check that a known mixture is recovered inside its own error
bar, and that two phases the data cannot tell apart are not reported as if
the split were exact.
"""

import numpy as np
import pytest

from utils.fingerprint_search import fingerprint_score
from utils.quant_errors import (
    chung_weight_esds, closed_esds, covariance_from_gram, format_weight,
    jeffreys_proportion_esd, scale_covariance,
)
from utils.rir_quant import pseudo_voigt, quantify


def test_closed_composition_matches_the_hand_calculation():
    # t = (1, 1), independent σ = 0.1 → w = 50 ± 3.535...
    terms = np.array([1.0, 1.0])
    cov = np.diag([0.01, 0.01])
    esd = closed_esds(terms, cov)
    assert esd[0] == pytest.approx(25.0 * np.sqrt(0.02))
    assert esd[1] == pytest.approx(esd[0])


def test_a_single_phase_is_100_percent_with_no_error():
    esd = closed_esds(np.array([4.0]), np.array([[0.5]]))
    assert esd[0] == 0.0


def test_an_rir_uncertainty_reaches_the_weight():
    # I = (10, 10), R = (1, 2), σ_R = (0.1, 0), intensities exact.
    # t = (10, 5), ∂w1/∂t1 = 2.222..., σ(w1) = 2.222...
    intensities = np.array([10.0, 10.0])
    cov = np.zeros((2, 2))
    without = chung_weight_esds(intensities, cov, np.array([1.0, 2.0]))
    with_rir = chung_weight_esds(
        intensities, cov, np.array([1.0, 2.0]), np.array([0.1, 0.0])
    )
    assert without[0] == pytest.approx(0.0)
    assert with_rir[0] == pytest.approx(100.0 * 5.0 / 225.0)
    assert with_rir[0] == pytest.approx(with_rir[1])


def test_doubling_the_misfit_doubles_the_scale_error():
    design = np.array([[1.0], [0.0], [1.0]])
    scales = np.array([2.0])
    mismatch = np.array([0.1, 0.2, -0.1])
    errors = np.ones(3)
    once = scale_covariance(design, design @ scales + mismatch, scales, errors)
    twice = scale_covariance(design, design @ scales + 2 * mismatch, scales, errors)
    assert once["esd"][0] > 0
    assert twice["esd"][0] == pytest.approx(2 * once["esd"][0])


def test_a_perfect_fit_has_no_statistical_error():
    design = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    scales = np.array([2.0, 3.0])
    result = scale_covariance(design, design @ scales, scales, np.ones(4))
    assert result["esd"] == pytest.approx([0.0, 0.0])


def test_identical_phases_are_not_reported_as_exactly_split():
    """Two copies of one pattern: the sum is known and the split is not."""
    column = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    design = np.column_stack([column, column])
    scales = np.array([1.0, 1.0])
    # Residual orthogonal to the column, so it is real misfit and not a
    # signal that would prefer one phase over the other.
    target = design @ scales + np.array([0.2, 0.0, 0.2, 0.0, 0.2])
    cov = scale_covariance(design, target, scales, np.ones(5))["cov"]
    esd = chung_weight_esds(scales, cov, np.ones(2))
    assert esd[0] > 20.0
    assert esd[0] == pytest.approx(esd[1])


def test_separated_peaks_are_much_better_determined_than_a_copy():
    design = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ])
    scales = np.array([1.0, 1.0])
    target = design @ scales + np.array([0.05, -0.05, 0.05, -0.05])
    cov = scale_covariance(design, target, scales, np.ones(4))["cov"]
    separated = chung_weight_esds(scales, cov, np.ones(2))

    column = np.array([1.0, 1.0, 0.0, 0.0])
    copied = np.column_stack([column, column])
    copied_target = copied @ scales + np.array([0.05, -0.05, 0.05, -0.05])
    copied_cov = scale_covariance(copied, copied_target, scales, np.ones(4))["cov"]
    degenerate = chung_weight_esds(scales, copied_cov, np.ones(2))
    assert separated[0] < 5.0
    assert degenerate[0] > separated[0] * 10


def test_a_singular_direction_is_not_given_zero_variance():
    gram = np.array([[2.0, 2.0], [2.0, 2.0]])
    cov = covariance_from_gram(gram, factor=1.0)
    # The sum is determined; the difference must not come out exact.
    difference = np.array([1.0, -1.0])
    variance = float(difference @ cov @ difference)
    assert variance > 1e6


def test_jeffreys_error_survives_a_perfect_match():
    perfect = jeffreys_proportion_esd(10, 10)
    half = jeffreys_proportion_esd(5, 10)
    assert perfect > 0
    assert half == pytest.approx(np.sqrt(0.25 / 10))
    assert perfect < half


def test_format_weight_hides_nothing_and_caps_an_undetermined_split():
    assert format_weight(12.34, 1.26) == "12.3±1.3"
    assert format_weight(12.34, None) == "12.3"
    assert format_weight(12.34, 0.001) == "12.3±<0.1"
    assert format_weight(50.0, 250.0) == "50.0±>100"


def _phase(name, positions, intensities, rir, rir_esd=None):
    phase = {"mineral": name, "rir": rir}
    if rir_esd is not None:
        phase["rir_esd"] = rir_esd
    return {
        "phase": phase,
        "theoretical_peaks": {
            "two_theta": np.asarray(positions, dtype=float),
            "intensity": np.asarray(intensities, dtype=float),
        },
    }


def test_rir_quant_recovers_a_noisy_mixture_inside_its_error_bar():
    two_theta = np.linspace(15.0, 55.0, 2000)
    quartz = _phase("Quartz", [20.0, 30.0, 42.0], [40.0, 100.0, 25.0], 1.0)
    albite = _phase("Albite", [22.5, 35.0, 48.0], [30.0, 70.0, 100.0], 2.0)
    # I = scale * Imax, and Imax is 100 for both, so Chung's terms are
    # scale/RIR. scale 1 and 6 with RIR 1 and 2 is a 25 / 75 mixture.
    intensity = (
        1.0 * pseudo_voigt(two_theta, [20.0, 30.0, 42.0], [40.0, 100.0, 25.0])
        + 6.0 * pseudo_voigt(two_theta, [22.5, 35.0, 48.0], [30.0, 70.0, 100.0])
    )
    rng = np.random.default_rng(4)
    intensity = intensity + rng.normal(0.0, 0.4, len(intensity))
    result = quantify(
        {"two_theta": two_theta, "intensity": intensity},
        [quartz, albite],
        max_shift=0.0,
    )
    reported = {phase["name"]: phase for phase in result["phases"]}
    for name, truth in (("Quartz", 25.0), ("Albite", 75.0)):
        weight = reported[name]["weight_percent"]
        esd = reported[name]["weight_percent_esd"]
        assert esd is not None and esd > 0
        assert weight == pytest.approx(truth, abs=4 * esd)
    assert reported["Quartz"]["weight_percent_esd"] == pytest.approx(
        reported["Albite"]["weight_percent_esd"]
    )
    assert result["reduced_chi2"] > 0


def test_an_rir_error_on_the_phase_widens_the_weight_error():
    two_theta = np.linspace(15.0, 55.0, 2000)
    intensity = (
        pseudo_voigt(two_theta, [20.0, 30.0], [50.0, 100.0])
        + pseudo_voigt(two_theta, [24.0, 36.0], [40.0, 100.0])
    )
    bare = quantify(
        {"two_theta": two_theta, "intensity": intensity},
        [_phase("Quartz", [20.0, 30.0], [50.0, 100.0], 1.0),
         _phase("Albite", [24.0, 36.0], [40.0, 100.0], 1.0)],
        max_shift=0.0,
    )
    wide = quantify(
        {"two_theta": two_theta, "intensity": intensity},
        [_phase("Quartz", [20.0, 30.0], [50.0, 100.0], 1.0, rir_esd=0.25),
         _phase("Albite", [24.0, 36.0], [40.0, 100.0], 1.0, rir_esd=0.25)],
        max_shift=0.0,
    )
    bare_esd = bare["phases"][0]["weight_percent_esd"]
    wide_esd = wide["phases"][0]["weight_percent_esd"]
    assert wide_esd > bare_esd


def test_one_quantified_phase_says_the_100_percent_is_only_normalization():
    two_theta = np.linspace(15.0, 40.0, 800)
    intensity = pseudo_voigt(two_theta, [20.0, 30.0], [40.0, 100.0])
    result = quantify(
        {"two_theta": two_theta, "intensity": intensity},
        [_phase("Quartz", [20.0, 30.0], [40.0, 100.0], 3.0)],
        max_shift=0.0,
    )
    phase = result["phases"][0]
    assert phase["weight_percent"] == pytest.approx(100.0)
    assert phase["weight_percent_esd"] == pytest.approx(0.0)
    assert "normalization" in phase["weight_esd_note"]


def test_fingerprint_line_count_carries_an_error():
    positions = np.array([20.0, 26.6, 36.5, 42.4, 50.1])
    intensities = np.array([20.0, 100.0, 30.0, 15.0, 25.0])
    info = fingerprint_score(
        positions, intensities, positions, intensities,
        tolerance=0.15, n_peaks=5, min_rel_intensity=5.0,
    )
    assert info["n_found"] == info["n_expected"] == 5
    assert info["line_fraction_esd"] > 0
    assert info["mean_abs_offset"] == pytest.approx(0.0)
