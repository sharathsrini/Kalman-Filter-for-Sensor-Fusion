"""Run a recording through the filter and keep everything needed to judge it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simulate import Drive
from .vehicle import VehicleFilter


@dataclass(frozen=True)
class Tuning:
    """What the filter believes about its sensors, and how it treats bad readings."""

    gyro_noise: float = 0.004
    accel_noise: float = 0.08
    gyro_bias_wander: float = 1e-4
    accel_bias_wander: float = 1e-3
    wheel_scale_wander: float = 1e-4
    wheel_noise: float = 0.05
    gps_noise: float = 0.6
    gps_arm: tuple[float, float] = (1.2, 0.3)
    gate: float | None = 0.999  # None accepts every reading
    patience: int | None = 15  # refused GPS fixes in a row before admitting to be lost
    lost_position: float = 30.0  # m of doubt added when that happens
    lost_heading: float = 0.5  # rad
    # 1-sigma doubt about the starting state, in the order of vehicle.STATE
    start_doubt: tuple[float, ...] = (1.0, 1.0, 0.1, 0.1, 0.006, 0.06, 0.02)


@dataclass
class FusionLog:
    mean: np.ndarray  # (n + 1, 7)
    cov: np.ndarray  # (n + 1, 7, 7)
    gps_steps: np.ndarray
    gps_surprise: np.ndarray
    gps_accepted: np.ndarray
    wheel_steps: np.ndarray
    wheel_surprise: np.ndarray
    wheel_accepted: np.ndarray


def run(drive: Drive, tuning: Tuning | None = None, seed: int = 0, start_error=None) -> FusionLog:
    """Filter one drive, starting from a deliberately wrong guess.

    The starting error is drawn from `start_doubt`, so the filter begins exactly
    as unsure as it should be. Pass `start_error` (east, north, heading, speed)
    to set it yourself, for example to see what a badly wrong start does. Wheel
    and GPS readings are used on the IMU step they were taken.
    """
    tuning = tuning or Tuning()
    doubt = np.asarray(tuning.start_doubt)
    guess = drive.truth[0] * [1, 1, 1, 1, 0, 0, 0]  # sensor errors start unknown: zero
    if start_error is None:
        start_error = np.random.default_rng([seed, 1]).normal(0, doubt[:4])
    guess[:4] += start_error
    vehicle = VehicleFilter(guess, np.diag(doubt**2), tuning)

    steps = len(drive.gyro)
    mean, cov = np.empty((steps + 1, 7)), np.empty((steps + 1, 7, 7))
    mean[0], cov[0] = vehicle.mean, vehicle.cov
    gps, wheels = [], []
    for k in range(1, steps + 1):
        vehicle.imu(drive.gyro[k - 1], drive.accel[k - 1], drive.dt)
        if k in drive.wheels:
            result = vehicle.wheels(drive.wheels[k])
            wheels.append((k, result.surprise, result.accepted))
        if k in drive.gps:
            result = vehicle.gps(drive.gps[k])
            gps.append((k, result.surprise, result.accepted))
        mean[k], cov[k] = vehicle.mean, vehicle.cov
    return FusionLog(mean, cov, *_columns(gps), *_columns(wheels))


def _columns(rows):
    if not rows:
        return np.empty(0, int), np.empty(0), np.empty(0, bool)
    step, surprise, accepted = zip(*rows, strict=True)
    return np.array(step), np.array(surprise), np.array(accepted)
