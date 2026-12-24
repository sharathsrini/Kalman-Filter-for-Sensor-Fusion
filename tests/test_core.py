import numpy as np
import pytest

from vehicle_fusion import correct, gate_limit, propagate


def random_belief(rng, n):
    root = rng.normal(size=(n, n))
    return rng.normal(size=n), root @ root.T + 0.1 * np.eye(n)


def test_filter_equals_solving_everything_at_once():
    """For a linear system, the last filter state is the least-squares answer."""
    rng = np.random.default_rng(0)
    n, steps = 3, 25
    start_mean, start_cov = random_belief(rng, n)
    transition = np.eye(n) + 0.1 * rng.normal(size=(n, n))
    motion_noise = random_belief(rng, n)[1]
    look = rng.normal(size=(2, n))
    noise = np.diag([0.3, 0.7])
    readings = rng.normal(size=(steps, 2))

    mean, cov = start_mean, start_cov
    for z in readings:
        mean, cov = transition @ mean, propagate(cov, transition, motion_noise)
        step = correct(mean, cov, z - look @ mean, look, noise)
        mean, cov = step.mean, step.cov

    # Unknowns: every state x_0 .. x_steps, stacked. Collect information, solve once.
    size = n * (steps + 1)
    info, vector = np.zeros((size, size)), np.zeros(size)
    info[:n, :n] += np.linalg.inv(start_cov)
    vector[:n] += np.linalg.solve(start_cov, start_mean)
    motion_info, look_info = np.linalg.inv(motion_noise), np.linalg.inv(noise)
    for k, z in enumerate(readings):
        link = np.zeros((n, size))
        link[:, k * n : (k + 1) * n] = -transition
        link[:, (k + 1) * n : (k + 2) * n] = np.eye(n)
        info += link.T @ motion_info @ link
        see = np.zeros((2, size))
        see[:, (k + 1) * n : (k + 2) * n] = look
        info += see.T @ look_info @ see
        vector += see.T @ look_info @ z
    everything = np.linalg.solve(info, vector)

    np.testing.assert_allclose(mean, everything[-n:], rtol=1e-7)
    np.testing.assert_allclose(cov, np.linalg.inv(info)[-n:, -n:], rtol=1e-7)


def test_correction_never_adds_doubt():
    rng = np.random.default_rng(1)
    for _ in range(50):
        mean, cov = random_belief(rng, 4)
        look = rng.normal(size=(2, 4))
        after = correct(mean, cov, rng.normal(size=2), look, np.eye(2)).cov
        assert np.linalg.eigvalsh(cov - after).min() > -1e-9
        assert np.linalg.eigvalsh(after).min() > 0
        np.testing.assert_array_equal(after, after.T)


def test_covariance_survives_a_nearly_perfect_sensor():
    cov = np.diag([1e6, 1e-6])
    look = np.array([[1.0, 1.0]])
    for _ in range(200):
        cov = correct(np.zeros(2), cov, [0.0], look, np.array([[1e-10]])).cov
    assert np.linalg.eigvalsh(cov).min() >= 0


def test_refused_reading_changes_nothing():
    mean, cov = np.zeros(2), np.eye(2)
    result = correct(mean, cov, [100.0], np.array([[1.0, 0.0]]), np.eye(1), keep=0.999)
    assert not result.accepted
    np.testing.assert_array_equal(result.mean, mean)
    np.testing.assert_array_equal(result.cov, cov)


@pytest.mark.parametrize("dof", [1, 2])
def test_gate_loses_the_promised_share_of_honest_readings(dof):
    rng = np.random.default_rng(3)
    surprise = np.sum(rng.normal(size=(200_000, dof)) ** 2, axis=1)
    assert np.mean(surprise > gate_limit(dof, 0.99)) == pytest.approx(0.01, abs=0.001)
