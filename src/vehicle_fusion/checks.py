"""Is the filter as good as it claims to be?

A small error is not enough. If the filter reports 10 cm of doubt while it is a
metre off, a planner that trusts it will clip a rack. These checks compare the
error that happened with the error the covariance predicted.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from .vehicle import HEADING, wrap


def errors(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    gap = np.asarray(estimate) - np.asarray(truth)
    gap[..., HEADING] = wrap(gap[..., HEADING])
    return gap


def scaled_error(gap: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Squared error in units of the claimed covariance, for each time step.

    Averages to the number of states when the claimed doubt is right, more when
    the filter is overconfident, less when it is too cautious.
    """
    return np.einsum("...i,...i->...", gap, np.linalg.solve(cov, gap[..., None])[..., 0])


def expected_band(dof: int, runs: int, confidence: float = 0.95) -> tuple[float, float]:
    """Where the average of `runs` independent scaled errors should fall."""
    tail = 0.5 * (1 - confidence)
    low, high = chi2.ppf([tail, 1 - tail], dof * runs) / runs
    return float(low), float(high)


def position_rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    gap = np.asarray(estimate)[:, :2] - np.asarray(truth)[:, :2]
    return float(np.sqrt(np.mean(np.sum(gap**2, axis=1))))
