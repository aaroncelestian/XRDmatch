"""
Estimated standard deviations for phase fractions and match counts.

A weight percent is a closed composition, w_i = 100 * t_i / sum(t). The
uncertainties here are the marginal standard deviations from the delta method,
so they already include the correlation that comes from the percentages having
to add to 100. They are not independent: in a two-phase mixture the two errors
are equal and opposite.

Scale uncertainties come from the curvature of the weighted least squares
objective at the solution, multiplied by the reduced chi-squared. A fit that
misses by more than the counting errors therefore reports a wider uncertainty,
which is the usual Rietveld convention. A direction the data cannot tell apart
from another — two phases with the same lines — is reported as a very large
error rather than as exact. Reference intensity ratios are taken as exact
unless the phase carries an ``rir_esd``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

WEIGHT_ERROR_NOTE = (
    "Estimated standard deviation from the least-squares covariance of the "
    "phase intensities, scaled by the reduced chi-squared of the fit, and "
    "counted on the points the modelled lines cover so the empty stretches "
    "of the scan do not dominate it. The percentages are correlated because "
    "they add to 100. I/Ic is taken as exact unless the phase carries an rir_esd."
)

SINGLE_PHASE_NOTE = (
    "Only one phase is in the normalization, so the result is 100% and the "
    "standard deviation is zero. That is not a measurement of how much of the "
    "sample this phase accounts for."
)

# Below this fraction of the largest curvature the direction is treated as
# unseen by the data, and its variance is reported at that floor rather than
# as zero. Zero would claim the split was known exactly.
_SINGULAR_FRACTION = 1e-8


def finite_esd(value) -> Optional[float]:
    """A usable standard deviation, or None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value < 0:
        return None
    return value


def read_rir_esd(mapping) -> Optional[float]:
    """An explicit uncertainty on I/Ic, if the phase actually carries one."""
    if not isinstance(mapping, dict):
        return None
    for key in ("rir_esd", "rir_error", "rir_uncertainty"):
        value = finite_esd(mapping.get(key))
        if value is not None and value > 0:
            return value
    return None


def format_weight(percent, esd, digits: int = 1) -> str:
    """``12.3±1.2``, or the bare number when no uncertainty was estimated."""
    try:
        percent = float(percent)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(percent):
        return "—"
    text = f"{percent:.{digits}f}"
    esd = finite_esd(esd)
    if esd is None:
        return text
    if esd >= 100:
        return f"{text}±>100"
    smallest = 0.5 * 10 ** (-digits)
    if 0 < esd < smallest:
        return f"{text}±<{smallest:.{digits}f}"
    return f"{text}±{esd:.{digits}f}"


def jeffreys_proportion_esd(n_found: int, n_expected: int) -> float:
    """
    Standard error of the fraction of lines found.

    A plain binomial error is zero when every line is found or none are, which
    reads as a certainty the count does not have. Half a count either way, a
    Jeffreys prior, leaves a small uncertainty on a perfect match.
    """
    try:
        n = int(n_expected)
        k = int(n_found)
    except (TypeError, ValueError):
        return float("nan")
    if n <= 0:
        return float("nan")
    k = min(max(k, 0), n)
    p = (k + 0.5) / (n + 1.0)
    return float(np.sqrt(p * (1.0 - p) / n))


def covariance_from_gram(gram: np.ndarray, factor: float) -> np.ndarray:
    """
    ``factor * gram⁻¹``, with a singular direction given a large variance.

    The pseudo-inverse would put zero variance on a direction the data cannot
    see, which is the claim that an undetermined quantity is known exactly.
    A direction flatter than ``_SINGULAR_FRACTION`` of the stiffest one is
    instead given the variance of that floor.
    """
    gram = np.asarray(gram, dtype=float)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] == 0:
        return np.zeros((0, 0))
    gram = 0.5 * (gram + gram.T)
    gram = np.nan_to_num(gram, nan=0.0, posinf=0.0, neginf=0.0)
    eigenvalues, vectors = np.linalg.eigh(gram)
    span = float(np.max(np.abs(eigenvalues))) if len(eigenvalues) else 0.0
    cutoff = _SINGULAR_FRACTION * span
    inverse = np.zeros_like(eigenvalues)
    for index, value in enumerate(eigenvalues):
        if span <= 0:
            inverse[index] = 0.0
        elif value > cutoff:
            inverse[index] = 1.0 / value
        else:
            inverse[index] = 1.0 / cutoff
    scale = float(factor) if np.isfinite(factor) and factor > 0 else 0.0
    cov = (vectors * (scale * inverse)) @ vectors.T
    return 0.5 * (cov + cov.T)


def scale_covariance(
    design: np.ndarray,
    target: np.ndarray,
    scales: np.ndarray,
    errors: Optional[np.ndarray] = None,
    *,
    free: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
) -> dict:
    """
    Covariance of linear scale factors at the current solution.

    ``target`` is the observed pattern with anything that is not a phase
    (the background) already removed. Scales that are not free — pinned, or
    driven to the zero bound — stay in the prediction and contribute nothing
    to the curvature, so their own variance is zero and the other phases still
    feel them as a fixed amount.
    """
    design = np.atleast_2d(np.asarray(design, dtype=float))
    if design.shape[0] == 1 and design.shape[1] != len(np.atleast_1d(scales)):
        design = design.T
    target = np.asarray(target, dtype=float)
    scales = np.atleast_1d(np.asarray(scales, dtype=float))
    n_points, n_scales = design.shape
    empty = {
        "cov": np.zeros((n_scales, n_scales)),
        "esd": np.full(n_scales, np.nan),
        "reduced_chi2": float("nan"),
        "chi2": float("nan"),
        "dof": 0,
        "n_obs": 0,
        "n_param": 0,
    }
    if n_points == 0 or n_scales == 0 or len(target) != n_points:
        return empty

    if errors is None:
        errors = np.sqrt(np.maximum(target, 1.0))
    errors = np.asarray(errors, dtype=float)
    if len(errors) != n_points:
        errors = np.sqrt(np.maximum(target, 1.0))

    use = np.isfinite(target) & np.isfinite(errors) & (errors > 0)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if len(mask) == n_points:
            use = use & mask
    if not np.any(use):
        use = np.isfinite(target)
    if not np.any(use):
        return empty

    design = design[use]
    target = target[use]
    sigma = np.maximum(errors[use], 1e-12)
    weights = 1.0 / sigma

    ceiling = float(np.max(scales)) if len(scales) else 0.0
    active = scales > max(1e-8, 1e-6 * max(ceiling, 0.0))
    column_norm = np.linalg.norm(design, axis=0)
    span = float(np.max(column_norm)) if len(column_norm) else 0.0
    active = active & (column_norm > 1e-8 * max(span, 1e-15))
    if free is not None:
        free = np.asarray(free, dtype=bool)
        if len(free) == n_scales:
            active = active & free

    cov = np.zeros((n_scales, n_scales))
    esd = np.full(n_scales, np.nan)
    residual = (target - design @ scales) * weights
    chi2 = float(residual @ residual)
    n_obs = int(len(target))
    n_param = int(np.sum(active))
    if n_param == 0:
        return {
            "cov": cov, "esd": esd, "reduced_chi2": float("nan"),
            "chi2": chi2, "dof": n_obs, "n_obs": n_obs, "n_param": 0,
        }

    weighted = design[:, active] * weights[:, None]
    gram = weighted.T @ weighted
    dof = max(n_obs - n_param, 1)
    factor = chi2 / dof
    cov_active = covariance_from_gram(gram, factor)
    index = np.where(active)[0]
    cov[np.ix_(index, index)] = cov_active
    esd[index] = np.sqrt(np.maximum(np.diag(cov_active), 0.0))
    return {
        "cov": cov,
        "esd": esd,
        "reduced_chi2": float(factor),
        "chi2": chi2,
        "dof": dof,
        "n_obs": n_obs,
        "n_param": n_param,
    }


def closed_esds(terms: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Marginal standard deviation of ``100 * t_i / sum(t)``.

    A term whose variance is not finite is left out of the curvature and its
    own error is missing. One term on its own is 100% by construction, so its
    error is zero.
    """
    terms = np.atleast_1d(np.asarray(terms, dtype=float))
    n = len(terms)
    esd = np.full(n, np.nan)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (n, n):
        return esd
    diagonal = np.diag(cov) if n else np.zeros(0)
    usable = np.isfinite(terms) & (terms >= 0) & np.isfinite(diagonal) & (diagonal >= 0)
    if not np.any(usable):
        return esd
    index = np.where(usable)[0]
    values = terms[index]
    total = float(np.sum(values))
    if total <= 0:
        return esd
    if len(index) == 1:
        esd[index[0]] = 0.0
        return esd

    curvature = 0.5 * (cov[np.ix_(index, index)] + cov[np.ix_(index, index)].T)
    curvature = np.nan_to_num(curvature, nan=0.0, posinf=0.0, neginf=0.0)
    gradient = np.empty((len(index), len(index)))
    for row, value in enumerate(values):
        gradient[row] = -100.0 * value / total ** 2
        gradient[row, row] += 100.0 / total
    variance = np.sum(gradient * (gradient @ curvature), axis=1)
    esd[index] = np.sqrt(np.maximum(variance, 0.0))
    return esd


def chung_weight_esds(
    intensities: np.ndarray,
    cov_intensity: np.ndarray,
    rirs: np.ndarray,
    rir_esds: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Weight-percent errors for Chung's method, ``t_i = I_i / RIR_i``.

    Intensities may be correlated. An RIR uncertainty, where one was supplied,
    is independent of the intensities and of the other phases.
    """
    intensities = np.atleast_1d(np.asarray(intensities, dtype=float))
    rirs = np.atleast_1d(np.asarray(rirs, dtype=float))
    n = len(intensities)
    esd = np.full(n, np.nan)
    if len(rirs) != n:
        return esd
    usable = (
        np.isfinite(intensities) & (intensities > 0)
        & np.isfinite(rirs) & (rirs > 0)
    )
    if not np.any(usable):
        return esd
    index = np.where(usable)[0]
    intensity = intensities[index]
    rir = rirs[index]
    cov = np.asarray(cov_intensity, dtype=float)
    if cov.shape != (n, n):
        return esd
    block = cov[np.ix_(index, index)]
    block = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)
    inverse_rir = 1.0 / rir
    cov_terms = inverse_rir[:, None] * block * inverse_rir[None, :]
    if rir_esds is not None:
        sigma = np.atleast_1d(np.asarray(rir_esds, dtype=float))
        if len(sigma) == n:
            sigma = sigma[index]
            extra = np.zeros(len(index))
            known = np.isfinite(sigma) & (sigma > 0)
            extra[known] = (intensity[known] * sigma[known] / rir[known] ** 2) ** 2
            cov_terms = cov_terms + np.diag(extra)
    esd[index] = closed_esds(intensity / rir, cov_terms)
    return esd
