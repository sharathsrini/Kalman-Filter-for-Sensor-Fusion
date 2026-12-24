"""The browser playground runs the same filter as the package, translated to JavaScript."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vehicle_fusion import Faults, Tuning, VehicleFilter, simulate

FUSION_JS = Path(__file__).parent.parent / "playground" / "fusion.js"
REPLAY = """
import fs from "node:fs";
import { VehicleFilter } from "./fusion.mjs";
const { start, patience, events } = JSON.parse(fs.readFileSync("drive.json"));
const filter = new VehicleFilter(start, { patience });
let refused = 0, lost = 0;
for (const [gyro, accel, wheel, fix] of events) {
  filter.imu(gyro, accel, 0.01);
  if (wheel !== null) filter.wheels(wheel);
  if (fix !== null && !filter.gps(fix)) refused++;
  if (fix !== null && filter.admittedLost) lost++;
}
const mean = Array.from(filter.x), cov = Array.from(filter.P, (row) => Array.from(row));
console.log(JSON.stringify({ mean, cov, refused, lost }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_javascript_filter_matches_python(tmp_path):
    faults = Faults(gps_outages=((30, 40),), gps_jump_chance=0.05, wheel_slip_chance=0.02)
    drive = simulate(seed=3, faults=faults)
    tuning = Tuning(patience=5)
    start = [*(drive.truth[0][:4] + [22, -2, 0.1, 0.1]), 0, 0, 0]  # 22 m off: it must get lost
    vehicle = VehicleFilter(start, np.diag(tuning.start_doubt) ** 2, tuning)

    events, refused = [], 0
    for k in range(1, 6001):
        gyro, accel = drive.gyro[k - 1], drive.accel[k - 1]
        wheel, fix = drive.wheels.get(k), drive.gps.get(k)
        events.append([gyro, accel, wheel, None if fix is None else list(fix)])
        vehicle.imu(gyro, accel, 0.01)
        if wheel is not None:
            vehicle.wheels(wheel)
        if fix is not None:
            refused += not vehicle.gps(fix).accepted

    shutil.copy(FUSION_JS, tmp_path / "fusion.mjs")
    (tmp_path / "replay.mjs").write_text(REPLAY)
    recording = {"start": [float(v) for v in start], "patience": 5, "events": events}
    (tmp_path / "drive.json").write_text(json.dumps(recording))
    done = subprocess.run(
        ["node", "replay.mjs"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    browser = json.loads(done.stdout)

    assert browser["refused"] == refused > 5
    assert browser["lost"] >= 1
    np.testing.assert_allclose(browser["mean"], vehicle.mean, atol=1e-9)
    np.testing.assert_allclose(browser["cov"], vehicle.cov, atol=1e-9)
