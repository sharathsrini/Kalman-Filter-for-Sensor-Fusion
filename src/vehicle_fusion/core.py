"""The two Kalman steps, written once and used by every sensor.

Nothing here knows about vehicles. A belief is a mean vector and a covariance
matrix. `propagate` ages a belief; `correct` folds in one measurement, or
refuses it when it disagrees with the belief by more than chance allows.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2


@dataclass(frozen=True)
class Correction:
    """What happened when a measurement met the belief."""

    mean: np.ndarray
    cov: np.ndarray
    surprise: float  # squared innovation in units of its own expected spread
    dof: int
    accepted: bool


@cache
def gate_limit(dof: int, keep: float) -> float:
    """Largest surprise a healthy sensor produces with probability `keep`."""
    return float(chi2.ppf(keep, dof))


def propagate(cov: np.ndarray, transition: np.ndarray, added: np.ndarray) -> np.ndarray:
    """Push a covariance through a (linearised) motion and add motion noise."""
    return _symmetric(transition @ cov @ transition.T + added)


def correct(
    mean: np.ndarray,
    cov: np.ndarray,
    innovation: np.ndarray,
    sensitivity: np.ndarray,
    noise: np.ndarray,
    keep: float | None = None,
) -> Correction:
    """Fold one measurement into the belief.

    `innovation` is measured minus expected, `sensitivity` is how the expected
    reading changes with the state, `noise` is the sensor covariance. With
    `keep` set (say 0.999), readings more surprising than that are left out and
    the belief comes back untouched.
    """
    innovation = np.atleast_1d(np.asarray(innovation, dtype=float))
    dof = innovation.size
    cross = cov @ sensitivity.T
    factor = cho_factor(_symmetric(sensitivity @ cross + noise))
    surprise = float(innovation @ cho_solve(factor, innovation))

    if keep is not None and surprise > gate_limit(dof, keep):
        return Correction(mean, cov, surprise, dof, accepted=False)

    gain = cho_solve(factor, cross.T).T
    # Joseph form: stays symmetric and positive even when rounding bites or the
    # gain is not the optimal one.
    keep_part = np.eye(mean.size) - gain @ sensitivity
    new_cov = keep_part @ cov @ keep_part.T + gain @ noise @ gain.T
    return Correction(mean + gain @ innovation, _symmetric(new_cov), surprise, dof, accepted=True)


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)
