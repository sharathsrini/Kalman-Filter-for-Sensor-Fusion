# The table and the sentences for the README are easier to read unbroken.
# ruff: noqa: E501
"""The filter on a real robot: the University of Michigan North Campus Long-Term dataset (NCLT).

    python examples/nclt.py            downloads four recordings (about 340 MB, plus 330 MB of ground
                                       truth) to ~/.cache/nclt, then writes examples/nclt.json,
                                       the figures and the numbers in the README
    python examples/nclt.py --check    does it all again and fails if anything has changed

The robot is a two-wheeled Segway that balances. The data is open (ODbL 1.0) and none of it is in this repo.

    N. Carlevaris-Bianco, A. K. Ushani and R. M. Eustice, "University of Michigan North Campus
    long-term vision and lidar dataset", International Journal of Robotics Research, 2016.
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np

from vehicle_fusion import Tuning, run
from vehicle_fusion.checks import errors, scaled_error
from vehicle_fusion.simulate import Drive
from vehicle_fusion.vehicle import wrap

HOME = "https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu"
CACHE = Path(os.environ.get("NCLT", Path.home() / ".cache" / "nclt"))
TUNED_ON, HELD_OUT = "2013-01-10", ("2012-11-16", "2012-02-04", "2012-01-08")
ROOT = Path(__file__).resolve().parent.parent
SAVED, README = ROOT / "examples" / "nclt.json", ROOT / "README.md"
MARKS = "<!-- nclt:begin -->", "<!-- nclt:end -->"

DT = 0.02  # s, the rate of the IMU
SITE = np.radians([42.293227, -83.709657])  # where the dataset puts its origin
GPS_ARM = (-0.24, 0.0)  # m, ahead of and left of the axle, from the dataset's paper


def fetch(day: str, cache: Path = CACHE) -> Path:
    """Downloads one recording unless it is there already."""
    cache.mkdir(parents=True, exist_ok=True)
    truth = cache / f"groundtruth_{day}.csv"
    if not truth.exists():
        _download(f"{HOME}/ground_truth/groundtruth_{day}.csv", truth)
    if not (cache / day / "ms25.csv").exists():
        archive = cache / f"{day}_sen.tar.gz"
        _download(f"{HOME}/sensor_data/{day}_sen.tar.gz", archive)
        with tarfile.open(archive) as tar:
            tar.extractall(cache, filter="data")
        archive.unlink()
    return cache


def _download(address: str, to: Path) -> None:
    print("downloading", address, file=sys.stderr)
    part = to.with_suffix(".part")
    urllib.request.urlretrieve(address, part)
    part.rename(to)


def metres(lat, lon):
    """East and north of the site, for angles in radians. Good to centimetres on a campus."""
    squash = 6.69437999014e-3
    bend = np.sqrt(1 - squash * np.sin(SITE[0]) ** 2)
    across = 6378137.0 / bend
    along = across * (1 - squash) / bend**2
    return np.stack([(lon - SITE[1]) * across * np.cos(SITE[0]), (lat - SITE[0]) * along], axis=-1)


def convert(imu, wheels, gps, truth) -> Drive:
    """The dataset's tables as a drive for the filter.

    The dataset counts x north, y east and turns clockwise. The package counts x east, y north
    and turns the other way. So headings become 90° minus heading, and turn rates change sign.
    """
    truth = truth[np.isfinite(truth).all(axis=1)]
    truth = truth[np.r_[True, np.diff(truth[:, 0]) > 0]]
    seconds = truth[:, 0] / 1e6
    time = np.arange(
        max(seconds[0], imu[0, 0] / 1e6) + 1, min(seconds[-1], imu[-1, 0] / 1e6) - 1, DT
    )
    north, east = (np.interp(time, seconds, truth[:, i]) for i in (1, 2))
    heading = np.pi / 2 - np.interp(time, seconds, np.unwrap(truth[:, 6]))
    speed = _smooth(
        np.gradient(east, DT) * np.cos(heading) + np.gradient(north, DT) * np.sin(heading), 11
    )
    nothing = np.zeros_like(time)
    states = np.column_stack([east, north, wrap(heading), speed, nothing, nothing, nothing])

    # Each IMU sample drives the step that ends at its own time, so take it half a step earlier.
    middle = time[1:] - DT / 2
    gyro = -np.interp(middle, imu[:, 0] / 1e6, imu[:, 9])
    accel = np.interp(middle, imu[:, 0] / 1e6, imu[:, 4])

    def steps(stamps):
        k = np.round((stamps / 1e6 - time[0]) / DT).astype(int)
        return k, (k >= 1) & (k < len(time))

    k, ok = steps(wheels[:, 0])
    ok &= np.isfinite(wheels).all(axis=1)
    rolled = dict(zip(k[ok].tolist(), wheels[ok, 1:3].mean(axis=1).tolist(), strict=True))
    k, ok = steps(gps[:, 0])
    ok &= gps[:, 1] == 3  # the receiver's own word that it has a full 3D fix
    fixes = dict(zip(k[ok].tolist(), metres(gps[ok, 3], gps[ok, 4]), strict=True))
    return Drive(DT, time - time[0], states, gyro, accel, rolled, fixes)


def _smooth(values, width):
    return np.convolve(np.pad(values, width // 2, mode="edge"), np.ones(width) / width, "valid")


def load(day: str, cache: Path = CACHE) -> Drive:
    folder = fetch(day, cache)
    tables = [
        np.loadtxt(folder / day / f"{name}.csv", delimiter=",")
        for name in ("ms25", "wheels", "gps")
    ]
    return convert(*tables, np.genfromtxt(folder / f"groundtruth_{day}.csv", delimiter=","))


# ------------------------------------------------------------------ settings

SHIPPED = Tuning(gps_arm=GPS_ARM)  # the package's defaults, which suit the simulated yard
GRID = [(noise, every) for noise in (4.0, 8.0, 15.0, 25.0) for every in (1.0, 5.0, 10.0)]


def settings(gps_noise: float) -> Tuning:
    """The accelerometer is left out, so the speed may change by about 1 m/s² on its own."""
    return replace(SHIPPED, accel_noise=7.0, gps_noise=gps_noise)


def without_accelerometer(drive: Drive) -> Drive:
    return replace(drive, accel=np.zeros_like(drive.accel))


def every(drive: Drive, seconds: float) -> Drive:
    """Keeps one GPS fix in so many seconds. Fixes right after each other repeat the same error."""
    kept, last = {}, -np.inf
    for k in sorted(drive.gps):
        if (k - last) * drive.dt >= seconds - 1e-6:
            kept[k] = drive.gps[k]
            last = k
    return replace(drive, gps=kept)


def choose(table) -> tuple[float, float]:
    """The rule: the smallest rms position error on the tuning drive. Nothing else is looked at."""
    return min(GRID, key=lambda g: table[f"{g[0]:g},{g[1]:g}"]["rms"])


# ------------------------------------------------------------------ measuring


def gps_alone(drive: Drive) -> np.ndarray:
    """Stay at the last fix until the next one comes."""
    k = np.array(sorted(drive.gps))
    last = np.searchsorted(k, np.arange(len(drive.time)), side="right") - 1
    fixes = np.array([drive.gps[i] for i in k])
    return np.where(last[:, None] >= 0, fixes[np.maximum(last, 0)], np.nan)


def rolled(drive: Drive) -> np.ndarray:
    """Wheels and gyro only, from the true start."""
    speed, now = np.empty(len(drive.time)), drive.truth[0, 3]
    for k in range(len(speed)):
        now = speed[k] = drive.wheels.get(k, now)
    heading = drive.truth[0, 2] + np.r_[0, np.cumsum(drive.gyro * drive.dt)]
    step = speed[:, None] * drive.dt * np.column_stack([np.cos(heading), np.sin(heading)])
    return drive.truth[0, :2] + np.cumsum(step, axis=0) - step[0]


def grade(drive: Drive, track, cov=None) -> dict:
    off = np.hypot(*(np.asarray(track)[:, :2] - drive.truth[:, :2]).T)
    off = off[np.isfinite(off)]
    out = {
        "median": np.median(off),
        "p95": np.percentile(off, 95),
        "max": off.max(),
        "rms": np.sqrt(np.mean(off**2)),
    }
    if cov is not None:  # east, north and heading; honest is 3
        gap = errors(np.asarray(track)[:, :3], drive.truth[:, :3])
        out["scaled"] = scaled_error(gap, cov[:, :3, :3]).mean()
    return {name: round(float(value), 3) for name, value in out.items()}


def fused(drive: Drive, tuning: Tuning, seconds: float | None = None):
    log = run(drive if seconds is None else every(drive, seconds), tuning)
    return log, grade(drive, log.mean, log.cov)


def agreement(day: str, drive: Drive) -> dict:
    """Each sensor against the truth, before anything is fused. 1 agrees, -1 is the wrong way round."""

    def like(a, b):
        a, b = (_smooth(v, 25)[::5] for v in (a, b))
        return round(float(np.corrcoef(a, b)[0, 1]), 2)

    turn = np.gradient(np.unwrap(drive.truth[:, 2]), DT)[1:]
    push = np.gradient(drive.truth[:, 3], DT)[1:]
    imu = np.loadtxt(CACHE / day / "ms25.csv", delimiter=",", usecols=(0, 9))
    fibre = np.loadtxt(CACHE / day / "kvh.csv", delimiter=",")
    begin = np.genfromtxt(CACHE / f"groundtruth_{day}.csv", delimiter=",", max_rows=50)
    begin = begin[np.isfinite(begin).all(axis=1)][0, 0] / 1e6
    clock = max(begin, imu[0, 0] / 1e6) + 1 + drive.time[1:]
    raw = np.interp(clock, imu[:, 0] / 1e6, imu[:, 1])
    fibre_turn = np.gradient(np.interp(clock, fibre[:, 0] / 1e6, np.unwrap(fibre[:, 1])), DT)
    speed = np.zeros(len(drive.time))
    k = np.array(sorted(drive.wheels))
    speed = np.interp(np.arange(len(speed)), k, [drive.wheels[i] for i in k])
    return {
        "imu turn": like(raw, turn),
        "fibre turn": like(fibre_turn, turn),
        "wheels": like(speed[1:], drive.truth[1:, 3]),
        "accelerometer": like(drive.accel, push),
    }


def worst(drive: Drive, log) -> dict:
    """The largest error, and what GPS was doing there."""
    off = np.hypot(*(log.mean[:, :2] - drive.truth[:, :2]).T)
    k = int(off.argmax())
    used = log.gps_steps[log.gps_accepted]
    before = used[used <= k]
    lie = max(
        (np.hypot(*(drive.gps[i] - drive.truth[i, :2])) for i in used if 0 <= k - i < 30 / DT),
        default=0,
    )
    return {
        "at": round(k * DT),
        "error": round(float(off[k]), 1),
        "claimed": round(float(np.sqrt(np.trace(log.cov[k, :2, :2]))), 1),
        "since fix": round(float((k - before[-1]) * DT if len(before) else k * DT), 1),
        "worst fix believed": round(float(lie), 1),
    }


def measure() -> dict:
    drive = load(TUNED_ON)
    calm = without_accelerometer(drive)
    grid = {f"{n:g},{s:g}": fused(calm, settings(n), s)[1] for n, s in GRID}
    noise, seconds = choose(grid)
    out = {"grid": grid, "chosen": [noise, seconds], "days": {}}
    for day in (TUNED_ON, *HELD_OUT):
        drive = load(day)
        calm = without_accelerometer(drive)
        log, score = fused(calm, settings(noise), seconds)
        path = np.hypot(*np.diff(drive.truth[::50, :2], axis=0).T).sum()
        out["days"][day] = {
            "minutes": round(drive.time[-1] / 60),
            "km": round(float(path) / 1000, 1),
            "sensors": agreement(day, drive),
            "GPS alone": grade(drive, gps_alone(drive)),
            "Wheels and gyro only": grade(drive, rolled(drive)),
            "Fused, as shipped": fused(drive, SHIPPED)[1],
            "Fused, new GPS settings only": fused(
                drive, replace(SHIPPED, gps_noise=noise), seconds
            )[1],
            "Fused, and accelerometer ignored": score,
            "worst": worst(calm, log),
        }
        if day == HELD_OUT[0]:
            draw(drive, log)
    return out


# ------------------------------------------------------------------ showing


def draw(drive: Drive, log) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), width_ratios=(1, 1.25))
    fixes = np.array([drive.gps[k] for k in sorted(drive.gps)])[::5]
    left.scatter(*fixes.T, s=3, color="#94a3b8", label="GPS")
    left.plot(*drive.truth[::25, :2].T, color="#1f2937", lw=4, alpha=0.35, label="truth")
    left.plot(*log.mean[::25, :2].T, color="#2563eb", lw=1.3, label="fused")
    low, high = drive.truth[:, :2].min(axis=0) - 60, drive.truth[:, :2].max(axis=0) + 60
    left.set(
        xlim=(low[0], high[0]),
        ylim=(low[1], high[1]),
        aspect="equal",
        xlabel="east [m]",
        ylabel="north [m]",
    )
    left.legend(frameon=False, loc="upper left", markerscale=3)
    minutes = drive.time[::25] / 60
    off = np.hypot(*(log.mean[::25, :2] - drive.truth[::25, :2]).T)
    claimed = 2 * np.sqrt(np.trace(log.cov[::25, :2, :2], axis1=1, axis2=2))
    right.fill_between(
        minutes, 0, claimed, color="#2563eb", alpha=0.18, lw=0, label="twice the error it expects"
    )
    right.plot(minutes, off, color="#dc2626", lw=1.2, label="actual error")
    right.set(xlabel="minutes", ylabel="position error [m]", ylim=(0, None))
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "nclt.png", dpi=110)
    plt.close(fig)


def render(data: dict) -> str:
    noise, seconds = data["chosen"]
    days = data["days"]
    methods = [
        name
        for name in days[TUNED_ON]
        if isinstance(days[TUNED_ON][name], dict) and "median" in days[TUNED_ON][name]
    ]

    def cell(score):
        return f"{score['median']:.1f} / {score['p95']:,.0f} / {score['max']:,.0f}"

    head = [
        f"{day}{' (tuned on this)' if day == TUNED_ON else ''}<br>{days[day]['km']} km, {days[day]['minutes']} min"
        for day in days
    ]
    lines = [
        "Position error in metres: **typical / 95% of the time below / worst**.",
        "",
        "| | " + " | ".join(head) + " |",
        "|---|" + "--:|" * len(days),
        *(
            f"| {name} | " + " | ".join(cell(days[d][name]) for d in days) + " |"
            for name in methods
        ),
        "| *Scaled error of that last filter. 3 is honest, more is overconfident* | "
        + " | ".join(f"{days[d][methods[-1]]['scaled']:.1f}" for d in days)
        + " |",
        "",
        f"The settings were chosen on the first recording only: believe one fix every {seconds:g} s, and take GPS to be good to {noise:g} m. The rule never sees the other three. "
        "(I did: before I wrote the rule, I had run one other setting on them, a fix every 5 s good to 15 m.)",
        "",
        "**As shipped, it fails.** The filter lets the accelerometer drive its speed. This robot balances on two wheels. To speed up it leans forward, and gravity then outweighs the push. "
        f"Compared with the true acceleration, the reading runs the other way (correlation {min(days[d]['sensors']['accelerometer'] for d in days):.2f} to {max(days[d]['sensors']['accelerometer'] for d in days):.2f}). "
        "No simulated yard warned me about that. Better GPS settings alone do not repair it.",
        "",
        "**Then GPS.** Fixes come five times a second, and each repeats the error of the one before. The filter took them for independent opinions and became far too sure. Listening less often helps, and is not enough: "
        f"the scaled error should be 3, and on the three recordings it was not tuned on it is {min(days[d][methods[-1]]['scaled'] for d in days if d != TUNED_ON):.1f} to {max(days[d][methods[-1]]['scaled'] for d in days):.1f}.",
        "",
        "**Where it still breaks:**",
        "",
        "| Recording | Largest error | It expected | Last fix it used | Worst fix it believed in the 30 s before |",
        "|---|--:|--:|--:|--:|",
    ]
    for d in days:
        w = days[d]["worst"]
        lines.append(
            f"| {d} | {w['error']:.0f} m | {w['claimed']:.0f} m | {w['since fix']:.0f} s ago | {w['worst fix believed']:.0f} m off |"
        )
    lines += [
        "",
        "There are two causes. In the long gaps, wheels and gyro carry the position alone and drift. And after a gap the doubt is large, so a GPS fix that is wrong by a building's width passes the check and pulls the filter along. "
        "Both leave it more certain than it should be.",
    ]
    return "\n".join(lines)


def block(page: str) -> str:
    return page.split(MARKS[0])[1].split(MARKS[1])[0].strip()


def main() -> None:
    data = measure()
    if "--check" in sys.argv:
        saved = json.loads(SAVED.read_text())
        assert render(data) == render(saved) == block(README.read_text(encoding="utf-8"))
        print("The README matches.")
        return
    SAVED.write_text(json.dumps(data, indent=1) + "\n")
    before, rest = README.read_text(encoding="utf-8").split(MARKS[0])
    README.write_text(
        f"{before}{MARKS[0]}\n{render(data)}\n{MARKS[1]}{rest.split(MARKS[1])[1]}", encoding="utf-8"
    )
    print(render(data))


if __name__ == "__main__":
    main()
