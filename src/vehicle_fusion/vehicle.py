"""A planar wheeled vehicle that also learns what is wrong with its sensors.

Seven numbers describe it: where it is, which way it points, how fast it goes,
and three slowly changing sensor errors that a real vehicle always has.

    east, north   position of the rear axle centre [m]
    heading       counter-clockwise from east [rad]
    speed         along the heading [m/s]
    gyro_bias     what the gyro reads at standstill [rad/s]
    accel_bias    what the accelerometer reads at standstill [m/s^2]
    wheel_scale   relative wheel speed error, e.g. a worn tyre reads high [-]

The IMU drives the prediction, so there is no guess about what the driver will
do next. Wheels and GPS then correct it. The maths is in docs/derivation.md.
"""

from __future__ import annotations

import numpy as np

from .core import Correction, correct, propagate

STATE = ("east", "north", "heading", "speed", "gyro_bias", "accel_bias", "wheel_scale")
EAST, NORTH, HEADING, SPEED, GYRO_BIAS, ACCEL_BIAS, WHEEL_SCALE = range(7)


def wrap(angle):
    """Bring an angle, or an array of them, into [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def move(state: np.ndarray, gyro: float, accel: float, dt: float) -> np.ndarray:
    """Advance the state by one IMU sample, using the pose halfway through it."""
    turn = gyro - state[GYRO_BIAS]
    push = accel - state[ACCEL_BIAS]
    mid_heading = state[HEADING] + 0.5 * turn * dt
    mid_speed = state[SPEED] + 0.5 * push * dt
    after = state.copy()
    after[EAST] += mid_speed * np.cos(mid_heading) * dt
    after[NORTH] += mid_speed * np.sin(mid_heading) * dt
    after[HEADING] = wrap(state[HEADING] + turn * dt)
    after[SPEED] += push * dt
    return after


def move_jacobians(state, gyro, accel, dt):
    """Derivatives of `move` with respect to the state and to (gyro, accel)."""
    mid_heading = state[HEADING] + 0.5 * (gyro - state[GYRO_BIAS]) * dt
    mid_speed = state[SPEED] + 0.5 * (accel - state[ACCEL_BIAS]) * dt
    cos, sin = np.cos(mid_heading), np.sin(mid_heading)

    by_imu = np.zeros((7, 2))
    by_imu[EAST] = [-0.5 * mid_speed * sin * dt**2, 0.5 * cos * dt**2]
    by_imu[NORTH] = [0.5 * mid_speed * cos * dt**2, 0.5 * sin * dt**2]
    by_imu[HEADING, 0] = dt
    by_imu[SPEED, 1] = dt

    by_state = np.eye(7)
    by_state[EAST, HEADING] = -mid_speed * sin * dt
    by_state[NORTH, HEADING] = mid_speed * cos * dt
    by_state[EAST, SPEED] = cos * dt
    by_state[NORTH, SPEED] = sin * dt
    # A bias acts like the opposite of the reading it spoils.
    by_state[:, [GYRO_BIAS, ACCEL_BIAS]] -= by_imu
    return by_state, by_imu


def antenna_position(state: np.ndarray, arm: np.ndarray) -> np.ndarray:
    """Where the GPS antenna is, `arm` metres ahead and to the left of the axle."""
    cos, sin = np.cos(state[HEADING]), np.sin(state[HEADING])
    return np.array(
        [
            state[EAST] + cos * arm[0] - sin * arm[1],
            state[NORTH] + sin * arm[0] + cos * arm[1],
        ]
    )


def antenna_jacobian(state: np.ndarray, arm: np.ndarray) -> np.ndarray:
    cos, sin = np.cos(state[HEADING]), np.sin(state[HEADING])
    jac = np.zeros((2, 7))
    jac[0, EAST] = jac[1, NORTH] = 1.0
    jac[0, HEADING] = -sin * arm[0] - cos * arm[1]
    jac[1, HEADING] = cos * arm[0] - sin * arm[1]
    return jac


def wheel_speed(state: np.ndarray) -> float:
    return state[SPEED] * (1.0 + state[WHEEL_SCALE])


def wheel_jacobian(state: np.ndarray) -> np.ndarray:
    jac = np.zeros((1, 7))
    jac[0, SPEED] = 1.0 + state[WHEEL_SCALE]
    jac[0, WHEEL_SCALE] = state[SPEED]
    return jac


class VehicleFilter:
    """Extended Kalman filter around the model above."""

    def __init__(self, mean, cov, tuning):
        self.mean = np.array(mean, dtype=float)
        self.cov = np.array(cov, dtype=float)
        self.tuning = tuning
        self.gps_refusals = 0  # in a row

    def imu(self, gyro: float, accel: float, dt: float) -> None:
        t = self.tuning
        by_state, by_imu = move_jacobians(self.mean, gyro, accel, dt)
        added = by_imu @ np.diag([t.gyro_noise**2, t.accel_noise**2]) @ by_imu.T
        for index, wander in (
            (GYRO_BIAS, t.gyro_bias_wander),
            (ACCEL_BIAS, t.accel_bias_wander),
            (WHEEL_SCALE, t.wheel_scale_wander),
        ):
            added[index, index] += wander**2 * dt
        self.mean = move(self.mean, gyro, accel, dt)
        self.cov = propagate(self.cov, by_state, added)

    def wheels(self, speed: float) -> Correction:
        return self._apply(
            [speed - wheel_speed(self.mean)],
            wheel_jacobian(self.mean),
            np.array([[self.tuning.wheel_noise**2]]),
        )

    def gps(self, east_north) -> Correction:
        """Use one fix. Too many refusals in a row mean the filter itself is lost."""
        arm = np.asarray(self.tuning.gps_arm, dtype=float)
        result = self._apply(
            np.asarray(east_north) - antenna_position(self.mean, arm),
            antenna_jacobian(self.mean, arm),
            np.eye(2) * self.tuning.gps_noise**2,
        )
        self.gps_refusals = 0 if result.accepted else self.gps_refusals + 1
        if self.tuning.patience is not None and self.gps_refusals >= self.tuning.patience:
            self._admit_lost()
        return result

    def _admit_lost(self) -> None:
        """Widen the doubt about the pose so the next fixes are listened to again."""
        self.cov[EAST, EAST] += self.tuning.lost_position**2
        self.cov[NORTH, NORTH] += self.tuning.lost_position**2
        self.cov[HEADING, HEADING] += self.tuning.lost_heading**2
        self.gps_refusals = 0

    def _apply(self, innovation, sensitivity, noise) -> Correction:
        result = correct(self.mean, self.cov, innovation, sensitivity, noise, self.tuning.gate)
        if result.accepted:
            self.mean = result.mean
            self.mean[HEADING] = wrap(self.mean[HEADING])
            self.cov = result.cov
        return result
