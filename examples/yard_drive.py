"""One hard drive from start to finish: a GPS blackout, false fixes and slipping wheels.

Run `python examples/yard_drive.py` to print the scores and redraw docs/figures.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vehicle_fusion import Faults, Tuning, run, simulate
from vehicle_fusion.checks import errors, expected_band, position_rmse, scaled_error

TRUTH, FUSED, WHEEL, GPS, BAD = "#1f2937", "#2563eb", "#d97706", "#94a3b8", "#dc2626"
FIGURES = Path(__file__).parent.parent / "docs" / "figures"
FAULTS = Faults(gps_outages=((45, 70),), gps_jump_chance=0.04, wheel_slip_chance=0.02)


def dead_reckon(drive):
    pose, speed, track = drive.truth[0, :3].copy(), drive.truth[0, 3], [drive.truth[0, :2].copy()]
    for k, turn in enumerate(drive.gyro, start=1):
        speed = drive.wheels.get(k, speed)
        pose[2] += turn * drive.dt
        pose[:2] += speed * drive.dt * np.array([np.cos(pose[2]), np.sin(pose[2])])
        track.append(pose[:2].copy())
    return np.array(track)


def draw_drive(drive, log, rolled):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), width_ratios=(1, 1.15))
    fixes = np.array(list(drive.gps.values()))
    bad = np.isin(list(drive.gps), list(drive.bad_gps))
    left.scatter(*fixes[~bad].T, s=6, color=GPS, label="GPS")
    left.scatter(*fixes[bad].T, s=24, marker="x", color=BAD, lw=1.2, label="false GPS")
    left.plot(*rolled.T, color=WHEEL, lw=1.6, label="wheels + gyro")
    left.plot(*drive.truth[:, :2].T, color=TRUTH, lw=4, alpha=0.35, label="truth")
    left.plot(*log.mean[:, :2].T, color=FUSED, lw=1.6, label="fused")
    left.set(aspect="equal", xlabel="east [m]", ylabel="north [m]")
    left.set_title("Two minutes in the yard", loc="left", weight="bold")
    left.legend(frameon=False, fontsize=9)

    actual = np.linalg.norm(log.mean[:, :2] - drive.truth[:, :2], axis=1)
    claimed = np.sqrt(log.cov[:, 0, 0] + log.cov[:, 1, 1])
    right.axvspan(45, 70, color="#fde68a", alpha=0.45, lw=0)
    right.text(57.5, 1.93, "no GPS", ha="center", va="top")
    right.plot(drive.time, claimed, "--", color=TRUTH, lw=1.4, label="error it expects (1σ)")
    right.plot(drive.time, actual, color=FUSED, lw=1.8, label="actual error")
    right.set(xlabel="time [s]", ylabel="position error [m]", ylim=(0, 2))
    right.set_title("It knows how wrong it may be", loc="left", weight="bold")
    right.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "yard_drive.png")


def draw_honesty(runs=40):
    fig, ax = plt.subplots(figsize=(12, 3.6))
    low, high = expected_band(dof=7, runs=runs)
    ax.axhspan(low, high, color="#dcfce7", label="where an honest filter stays (95 %)")
    settings = (
        ("this filter", FUSED, Tuning(gate=None)),
        ("told that the gyro offset never drifts", BAD, Tuning(gate=None, gyro_bias_wander=0.0)),
    )
    for name, colour, tuning in settings:
        curves = []
        for seed in range(runs):
            drive = simulate(200 + seed, faults=Faults(gps_outages=((45, 70),)))
            log = run(drive, tuning, seed=seed)
            curves.append(scaled_error(errors(log.mean, drive.truth), log.cov))
        average = np.mean(curves, axis=0)
        ax.semilogy(
            drive.time, average, color=colour, lw=1.6, label=f"{name} (mean {average.mean():.1f})"
        )
    ax.set(xlabel="time [s]", ylabel="error ÷ claimed doubt")
    ax.set_title(
        f"Average over {runs} drives. Seven states, so it should be 7", loc="left", weight="bold"
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "honesty.png")


def save(fig, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e5e7eb")
        ax.set_axisbelow(True)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)


def main():
    table = []
    for seed in range(20):
        drive = simulate(seed, faults=FAULTS)
        table.append(
            (
                position_rmse(dead_reckon(drive), drive.truth),
                position_rmse(run(drive, Tuning(gate=None), seed=seed).mean, drive.truth),
                position_rmse(run(drive, seed=seed).mean, drive.truth),
            )
        )
    print("typical position error over 20 drives with all faults on")
    for name, value in zip(
        ("wheels + gyro", "fused, no gate", "fused"), np.median(table, axis=0), strict=True
    ):
        print(f"  {name:<15} {value:6.2f} m")
    drive = simulate(8, faults=FAULTS)
    draw_drive(drive, run(drive, seed=8), dead_reckon(drive))
    draw_honesty()


if __name__ == "__main__":
    main()
