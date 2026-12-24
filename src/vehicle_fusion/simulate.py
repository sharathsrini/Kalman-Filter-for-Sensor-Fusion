"""A made-up yard drive and the imperfect sensors that record it.

Everything is generated here. No recorded or customer data is used anywhere in
this repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .vehicle import SPEED, antenna_position, wrap

# (seconds, acceleration m/s^2, turn rate rad/s): pull away, loop round the
# yard, slow down to dock, wait, and drive off again.
YARD_LOOP = (
    (4, 0.0, 0.0),
    (8, 0.5, 0.0),
    (14, 0.0, 0.0),
    (8, 0.0, 0.2),
    (12, 0.1, 0.0),
    (8, -0.15, 0.2),
    (18, 0.0, -0.02),
    (8, 0.0, 0.2),
    (8, -0.4, 0.0),
    (4, 0.0, -0.1),
    (4, -0.2, 0.0),
    (6, 0.0, 0.0),
    (8, 0.45, 0.0),
    (10, 0.0, -0.16),
)


@dataclass(frozen=True)
class SensorSpec:
    """True sensor quality. The filter never sees this object."""

    imu_hz: int = 100
    wheel_hz: int = 20
    gps_hz: int = 5
    gyro_noise: float = 0.004  # rad/s, one sample
    accel_noise: float = 0.08  # m/s^2, one sample
    gyro_bias: float = 0.006  # rad/s, 1-sigma spread of the unknown offset
    accel_bias: float = 0.06  # m/s^2, 1-sigma
    wheel_scale: float = 0.02  # 1-sigma, so a tyre is typically off by 2 %
    gyro_bias_wander: float = 1e-4  # per square root of a second
    accel_bias_wander: float = 1e-3
    wheel_scale_wander: float = 1e-4
    wheel_noise: float = 0.05  # m/s
    gps_noise: float = 0.6  # m, each axis
    gps_arm: tuple[float, float] = (1.2, 0.3)  # m ahead of and left of the axle


@dataclass(frozen=True)
class Faults:
    """Things that go wrong on real sites."""

    gps_outages: tuple[tuple[float, float], ...] = ()  # (start, end) in seconds
    gps_jump_chance: float = 0.0  # reflections off racks and trailers
    gps_jump_size: float = 12.0  # m
    wheel_slip_chance: float = 0.0  # a wheel spinning on a wet floor
    wheel_slip_size: float = 1.5  # m/s


@dataclass
class Drive:
    """One recording: truth for grading, sensor streams for the filter."""

    dt: float
    time: np.ndarray
    truth: np.ndarray  # (n + 1, 7), columns as in vehicle.STATE
    gyro: np.ndarray
    accel: np.ndarray
    wheels: dict[int, float] = field(default_factory=dict)  # keyed by IMU step
    gps: dict[int, np.ndarray] = field(default_factory=dict)
    bad_wheels: set[int] = field(default_factory=set)
    bad_gps: set[int] = field(default_factory=set)


def simulate(seed=0, spec=None, faults=None, plan=YARD_LOOP, start=None) -> Drive:
    """Drive the plan once and record it."""
    spec, faults = spec or SensorSpec(), faults or Faults()
    rng = np.random.default_rng(seed)
    dt = 1.0 / spec.imu_hz
    steps = round(sum(part[0] for part in plan) * spec.imu_hz)
    accel_true, turn_true = _smooth_commands(plan, steps, dt)

    truth = np.zeros((steps + 1, 7))
    if start is not None:
        truth[0, :4] = start
    truth[:, 4] = _wandering(rng, spec.gyro_bias, spec.gyro_bias_wander, steps, dt)
    truth[:, 5] = _wandering(rng, spec.accel_bias, spec.accel_bias_wander, steps, dt)
    truth[:, 6] = _wandering(rng, spec.wheel_scale, spec.wheel_scale_wander, steps, dt)
    _integrate_path(truth, accel_true, turn_true, dt)

    drive = Drive(
        dt=dt,
        time=np.arange(steps + 1) * dt,
        truth=truth,
        gyro=turn_true + truth[:-1, 4] + rng.normal(0, spec.gyro_noise, steps),
        accel=accel_true + truth[:-1, 5] + rng.normal(0, spec.accel_noise, steps),
    )
    _record_wheels(drive, spec, faults, rng)
    _record_gps(drive, spec, faults, rng)
    return drive


def _smooth_commands(plan, steps, dt):
    """Turn the stepwise plan into something a heavy vehicle could follow."""
    raw = np.concatenate([np.tile(part[1:], (round(part[0] / dt), 1)) for part in plan])[:steps]
    width = round(0.8 / dt)
    bump = np.hanning(width + 2)[1:-1]
    bump /= bump.sum()
    padded = np.pad(raw, ((width, width), (0, 0)))
    smooth = np.stack([np.convolve(padded[:, k], bump, mode="same") for k in (0, 1)], axis=1)
    return smooth[width:-width].T


def _wandering(rng, spread, wander, steps, dt):
    path = np.empty(steps + 1)
    path[0] = rng.normal(0, spread)
    path[1:] = path[0] + np.cumsum(rng.normal(0, wander * np.sqrt(dt), steps))
    return path


def _integrate_path(truth, accel, turn, dt, fine=10):
    """Integrate much finer than the filter does, so it is not marking its own homework."""
    east, north, heading, speed = truth[0, :4]
    h = dt / fine
    for k in range(accel.size):
        for _ in range(fine):
            mid_heading, mid_speed = heading + 0.5 * h * turn[k], speed + 0.5 * h * accel[k]
            east += h * mid_speed * np.cos(mid_heading)
            north += h * mid_speed * np.sin(mid_heading)
            heading += h * turn[k]
            speed += h * accel[k]
        truth[k + 1, :4] = east, north, wrap(heading), speed


def _record_wheels(drive, spec, faults, rng):
    every = spec.imu_hz // spec.wheel_hz
    for k in range(every, len(drive.time), every):
        state = drive.truth[k]
        reading = state[SPEED] * (1 + state[6]) + rng.normal(0, spec.wheel_noise)
        if rng.random() < faults.wheel_slip_chance:
            reading += faults.wheel_slip_size * rng.uniform(0.7, 1.3)
            drive.bad_wheels.add(k)
        drive.wheels[k] = float(reading)


def _record_gps(drive, spec, faults, rng):
    every = spec.imu_hz // spec.gps_hz
    arm = np.asarray(spec.gps_arm)
    for k in range(every, len(drive.time), every):
        now = drive.time[k]
        fix = antenna_position(drive.truth[k], arm) + rng.normal(0, spec.gps_noise, 2)
        jumped = rng.random() < faults.gps_jump_chance
        direction = rng.uniform(-np.pi, np.pi)
        if any(begin <= now < end for begin, end in faults.gps_outages):
            continue
        if jumped:
            offset = faults.gps_jump_size * rng.uniform(0.7, 1.3)
            fix = fix + offset * np.array([np.cos(direction), np.sin(direction)])
            drive.bad_gps.add(k)
        drive.gps[k] = fix


__all__ = ["Drive", "Faults", "SensorSpec", "YARD_LOOP", "simulate"]
