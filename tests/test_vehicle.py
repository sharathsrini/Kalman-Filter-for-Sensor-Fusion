import numpy as np
import pytest

from vehicle_fusion import Tuning, VehicleFilter
from vehicle_fusion.vehicle import (
    antenna_jacobian,
    antenna_position,
    move,
    move_jacobians,
    wheel_jacobian,
    wheel_speed,
    wrap,
)

ARM = np.array([1.2, 0.3])


def nudge(function, at, step=1e-6):
    columns = []
    for i in range(at.size):
        up, down = at.copy(), at.copy()
        up[i] += step
        down[i] -= step
        columns.append((np.atleast_1d(function(up)) - np.atleast_1d(function(down))) / (2 * step))
    return np.array(columns).T


@pytest.fixture(params=range(5))
def state(request):
    rng = np.random.default_rng(request.param)
    return rng.normal(size=7) * [50, 50, 1.0, 4, 0.02, 0.1, 0.03]


def test_motion_slopes_match_brute_force(state):
    by_state, by_imu = move_jacobians(state, 0.3, -0.4, 0.05)
    np.testing.assert_allclose(
        by_state, nudge(lambda s: move(s, 0.3, -0.4, 0.05), state), atol=1e-7
    )
    imu = np.array([0.3, -0.4])
    np.testing.assert_allclose(by_imu, nudge(lambda u: move(state, *u, 0.05), imu), atol=1e-7)


def test_sensor_slopes_match_brute_force(state):
    np.testing.assert_allclose(
        antenna_jacobian(state, ARM), nudge(lambda s: antenna_position(s, ARM), state), atol=1e-7
    )
    np.testing.assert_allclose(wheel_jacobian(state), nudge(wheel_speed, state), atol=1e-7)


def test_half_circle_ends_where_geometry_says():
    state = np.array([0, 0, 0, 3.0, 0, 0, 0])
    for _ in range(1000):
        state = move(state, np.pi / 10, 0.0, 0.01)
    np.testing.assert_allclose(state[:2], [0, 2 * 3.0 * 10 / np.pi], atol=1e-3)


def test_biases_are_subtracted():
    clean = move(np.array([0, 0, 0.2, 2.0, 0, 0, 0]), 0.1, 0.5, 0.1)
    biased = move(np.array([0, 0, 0.2, 2.0, 0.03, -0.2, 0]), 0.13, 0.3, 0.1)
    np.testing.assert_allclose(clean[:4], biased[:4])


def test_wrap_stays_in_range():
    angles = np.linspace(-20, 20, 1001)
    wrapped = wrap(angles)
    assert wrapped.min() >= -np.pi and wrapped.max() < np.pi
    np.testing.assert_allclose(np.cos(wrapped), np.cos(angles), atol=1e-12)


def test_heading_survives_crossing_west():
    """Turning through +/-180 degrees must not look like a full-circle error."""
    start = np.array([0, 0, np.pi - 0.05, 2.0, 0, 0, 0])
    vehicle = VehicleFilter(start, np.eye(7) * 1e-4, Tuning())
    truth = start.copy()
    for _ in range(100):
        vehicle.imu(0.2, 0.0, 0.01)
        truth = move(truth, 0.2, 0.0, 0.01)
        vehicle.gps(antenna_position(truth, ARM))
    assert abs(wrap(vehicle.mean[2] - truth[2])) < 1e-6
