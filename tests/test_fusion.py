"""End-to-end checks: accuracy, faults, and whether the confidence is justified."""

from dataclasses import replace

import numpy as np
import pytest

from vehicle_fusion import Faults, SensorSpec, Tuning, run, simulate
from vehicle_fusion.checks import errors, expected_band, position_rmse, scaled_error

HALL = Faults(gps_outages=((45, 70),))
ROUGH = Faults(gps_jump_chance=0.04, wheel_slip_chance=0.02)


def position_error(log, drive):
    return np.linalg.norm(log.mean[:, :2] - drive.truth[:, :2], axis=1)


def test_same_seed_same_drive():
    first, second = simulate(3), simulate(3)
    np.testing.assert_array_equal(first.truth, second.truth)
    np.testing.assert_array_equal(first.gyro, second.gyro)


def test_filter_only_sees_sensor_readings():
    """Corrupting the truth after the start must not change the estimate."""
    drive = simulate(0)
    blind = replace(
        drive, truth=np.vstack([drive.truth[:1], np.full_like(drive.truth[1:], np.nan)])
    )
    np.testing.assert_array_equal(run(drive).mean, run(blind).mean)


def test_beats_gps_alone():
    for seed in range(5):
        drive = simulate(seed)
        assert position_rmse(run(drive, seed=seed).mean, drive.truth) < 0.5 * 0.6 * np.sqrt(2)


def test_perfect_sensors_give_a_near_perfect_path():
    spec = SensorSpec(
        gyro_noise=0, accel_noise=0, gyro_bias=0, accel_bias=0, wheel_scale=0,
        gyro_bias_wander=0, accel_bias_wander=0, wheel_scale_wander=0, wheel_noise=0, gps_noise=0,
    )  # fmt: skip
    drive = simulate(0, spec=spec)
    assert position_error(run(drive, start_error=(0, 0, 0, 0)), drive).max() < 0.01


def test_confidence_is_justified_even_without_gps():
    runs, curves = 25, []
    for seed in range(runs):
        drive = simulate(500 + seed, faults=HALL)
        log = run(drive, Tuning(gate=None), seed=seed)
        curves.append(scaled_error(errors(log.mean, drive.truth), log.cov))
    average = np.mean(curves, axis=0)
    low, high = expected_band(dof=7, runs=runs)
    assert np.mean((average > low) & (average < high)) > 0.85
    hall = average[4500:7000]
    assert low < hall.mean() < high


def test_check_catches_an_overconfident_filter():
    """The honesty check is worthless if it passes everything."""
    drive = simulate(0)
    log = run(drive, Tuning(gate=None, gyro_noise=0.0004, gyro_bias_wander=0.0))
    assert scaled_error(errors(log.mean, drive.truth), log.cov)[-2000:].mean() > 30


def test_learns_the_sensor_faults():
    gaps = []
    for seed in range(10):
        drive = simulate(seed)
        log = run(drive, seed=seed)
        gaps.append((log.mean[-1] - drive.truth[-1])[4:])
    typical_fault = np.array([0.006, 0.06, 0.02])
    left_over = np.sqrt(np.mean(np.square(gaps), axis=0))
    assert np.all(left_over < 0.3 * typical_fault)


def test_faulty_fixes_are_refused_and_honest_ones_kept():
    for seed in range(5):
        drive = simulate(seed, faults=ROUGH)
        log = run(drive, seed=seed)
        bad = np.isin(log.gps_steps, list(drive.bad_gps))
        assert not log.gps_accepted[bad].any()
        assert log.gps_accepted[~bad].mean() > 0.98


def test_recovers_after_being_moved():
    drive = simulate(1)
    moved = (25.0, -20.0, 0.6, 0.0)
    assert position_error(run(drive, start_error=moved), drive)[-3000:].mean() < 0.3


@pytest.mark.parametrize("outage", [(0, 20), (100, 120)])
def test_outage_at_either_end(outage):
    drive = simulate(2, faults=Faults(gps_outages=(outage,)))
    log = run(drive, seed=2)
    assert np.isfinite(log.mean).all() and np.isfinite(log.cov).all()
