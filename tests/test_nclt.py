"""The conversion from the NCLT dataset, on lines written by hand, so that nothing is downloaded."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
import nclt  # noqa: E402

SECONDS = np.arange(0, 20, 0.02)
START = 1_357_847_238_000_000  # µs, a time like the ones in the dataset


def tables(heading, turn=0.0, speed=1.0):
    """A robot in the dataset's frame: x north, y east, heading clockwise from north."""
    clock = START + SECONDS * 1e6
    angle = heading + turn * SECONDS
    north, east = np.cumsum(speed * np.cos(angle)) * 0.02, np.cumsum(speed * np.sin(angle)) * 0.02
    nothing = np.zeros_like(SECONDS)
    truth = np.column_stack([clock, north, east, nothing, nothing, nothing, angle])
    imu = np.column_stack([clock, *[nothing] * 3, nothing + 0.3, *[nothing] * 4, nothing + turn])
    wheels = np.column_stack([clock, nothing + speed - 0.1, nothing + speed + 0.1])
    lat = nclt.SITE[0] + north / 6_368_000
    lon = nclt.SITE[1] + east / (6_388_000 * np.cos(nclt.SITE[0]))
    gps = np.column_stack([clock, nothing + 3, nothing + 9, lat, lon, nothing, nothing, nothing])[
        ::10
    ]
    return imu, wheels, gps, truth


@pytest.mark.parametrize(
    "compass, east, north", [(0, 0, 1), (90, 1, 0), (180, 0, -1), (270, -1, 0)]
)
def test_the_compass_becomes_east_and_north(compass, east, north):
    drive = nclt.convert(*tables(np.radians(compass)))
    went = drive.truth[-1, :2] - drive.truth[0, :2]
    assert went / np.hypot(*went) == pytest.approx([east, north], abs=1e-6)
    assert [np.cos(drive.truth[5, 2]), np.sin(drive.truth[5, 2])] == pytest.approx(
        [east, north], abs=1e-6
    )
    assert drive.truth[100, 3] == pytest.approx(1, abs=1e-3)


def test_a_right_turn_is_negative_for_the_gyro_and_for_the_truth():
    drive = nclt.convert(*tables(0.3, turn=0.1))
    assert drive.gyro == pytest.approx(-0.1)
    assert np.diff(np.unwrap(drive.truth[:, 2])) / drive.dt == pytest.approx(-0.1, abs=1e-4)


def test_fixes_lie_on_the_path():
    drive = nclt.convert(*tables(np.radians(40)))
    assert len(drive.gps) > 50
    for k, fix in drive.gps.items():
        assert fix == pytest.approx(drive.truth[k, :2], abs=0.1)


def test_only_full_fixes_and_finite_wheel_speeds_are_kept():
    imu, wheels, gps, truth = tables(0.0)
    gps[20:, 1] = 2
    wheels[300, 1] = np.nan
    drive = nclt.convert(imu, wheels, gps, truth)
    assert 0 < len(drive.gps) <= 20
    assert len(drive.wheels) == len(drive.time) - 2  # step 0 and the broken one
    assert list(drive.wheels.values()) == pytest.approx([1.0] * len(drive.wheels))


def test_metres_match_a_survey_grade_formula():
    pyproj = pytest.importorskip("pyproj")
    lat, lon = nclt.SITE + np.radians([0.003, -0.005])
    side = pyproj.Geod(ellps="WGS84")
    azimuth, _, far = side.inv(*np.degrees([nclt.SITE[1], nclt.SITE[0], lon, lat]))
    expected = far * np.sin(np.radians(azimuth)), far * np.cos(np.radians(azimuth))
    assert nclt.metres(lat, lon) == pytest.approx(expected, abs=0.05)


def test_thinning_keeps_the_time_between_fixes():
    drive = nclt.convert(*tables(0.0))
    kept = np.array(sorted(nclt.every(drive, 5).gps))
    assert (np.diff(kept) * drive.dt >= 5 - 1e-6).all() and len(kept) == 4


def test_the_rule_looks_only_at_the_error():
    table = {f"{n:g},{s:g}": {"rms": 9.0, "scaled": 3.0} for n, s in nclt.GRID}
    table["15,5"] = {"rms": 2.0, "scaled": 80.0}
    assert nclt.choose(table) == (15.0, 5.0)


def test_the_readme_shows_the_saved_numbers():
    saved = json.loads(nclt.SAVED.read_text())
    assert nclt.block(nclt.README.read_text(encoding="utf-8")) == nclt.render(saved)
    assert list(nclt.choose(saved["grid"])) == saved["chosen"]
