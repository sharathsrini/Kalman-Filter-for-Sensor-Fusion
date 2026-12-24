<p align="center"><img src="assets/banner.svg" width="100%" alt="Kalman Filter for Sensor Fusion: Predict, measure, correct: one good estimate from noisy sensors"></p>

<p align="center"><a href="https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion/actions/workflows/run.yml/badge.svg" alt="Tests"></a></p>

<h2 align="center">Learn the Kalman filter by trying to break one</h2>

<p align="center"><a href="https://sharathsrini.github.io/fusion/"><img src="docs/figures/fool_the_filter.gif" width="640" alt="A truck seen from above. The filter refuses a fake GPS fix, coasts through a GPS blackout, loses the truck when it is teleported, then admits it is lost and finds it again"></a></p>

<p align="center"><b><a href="https://sharathsrini.github.io/fusion/">▶ Play with it in your browser</a></b> · nothing to install, works on a phone</p>

Where is the vehicle, and **how sure are we**? This repo fuses wheel odometry, an IMU and GPS into one answer to both questions. There are three ways in:

- **[Play](https://sharathsrini.github.io/fusion/).** Block GPS, fake a fix, spin the wheels or teleport the truck, and watch the filter cope. Then switch its defences off.
- **[Learn](#the-course).** Eight short notebooks start with two people measuring the same gap and end with a filter that survives GPS blackouts, false fixes and slipping wheels. Every claim is tested by an experiment you can change, and the exercises come with answers.
- **[Build](#the-package).** `vehicle_fusion` is a small Python package that needs only numpy and scipy and is tested on every push.

<img src="docs/figures/yard_drive.png" width="100%" alt="Left: true path, GPS fixes, dead reckoning drifting away and the fused path on top of the truth. Right: actual position error staying close to the error the filter expects, growing during a 25 second GPS outage">

| Typical position error, 20 simulated drives with every fault switched on | |
|---|---|
| Wheels and gyro only | 21.7 m |
| Fused, but believing every reading | 0.66 m |
| **Fused** | **0.27 m** |

Everything runs on simulated data. No recorded or customer data is used anywhere.

## The course

| | Chapter | The question it answers | Run it |
|---|---|---|---|
| 1 | [Two unreliable witnesses](course/01_two_unreliable_witnesses.ipynb) | Why is one sensor never enough? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/01_two_unreliable_witnesses.ipynb) |
| 2 | [Combining two opinions](course/02_combining_two_opinions.ipynb) | How much should each one count? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/02_combining_two_opinions.ipynb) |
| 3 | [Predict, then correct](course/03_predict_then_correct.ipynb) | How do you estimate a speed nobody measured? Is the filter really optimal? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/03_predict_then_correct.ipynb) |
| 4 | [Teaching it to turn](course/04_teaching_it_to_turn.ipynb) | What changes when motion is not a straight line, and when does the trick fail? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/04_teaching_it_to_turn.ipynb) |
| 5 | [Learning what is wrong with the sensors](course/05_learning_what_is_wrong.ipynb) | Can the filter find a gyro offset by itself? What must the vehicle do for that? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/05_learning_what_is_wrong.ipynb) |
| 6 | [Bad days](course/06_bad_days.ipynb) | What if GPS disappears, or lies? What if the filter is the one that is wrong? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/06_bad_days.ipynb) |
| 7 | [Is it honest?](course/07_is_it_honest.ipynb) | Is the confidence justified, and can you tell without knowing the truth? | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/07_is_it_honest.ipynb) |
| 8 | [Where it breaks](course/08_where_it_breaks.ipynb) | Late readings, a bad start, errors with a memory | [Colab](https://colab.research.google.com/github/sharathsrini/Kalman-Filter-for-Sensor-Fusion/blob/master/course/08_where_it_breaks.ipynb) |

You need basic Python and to have seen a matrix before. The maths is introduced when a problem asks for it, and collected in [docs/derivation.md](docs/derivation.md). The Colab links need only a browser. To work on your own machine:

```bash
git clone https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion.git
cd Kalman-Filter-for-Sensor-Fusion
pip install -e ".[course]"        # Python 3.10 or newer
jupyter lab course
```

## The package

```python
from vehicle_fusion import Faults, run, simulate
from vehicle_fusion.checks import position_rmse

drive = simulate(seed=1, faults=Faults(gps_outages=((45, 70),), gps_jump_chance=0.04))
log = run(drive, seed=1)

print(position_rmse(log.mean, drive.truth))   # metres
print(log.gps_accepted.mean())                # share of GPS fixes it believed
```

To feed it your own sensors, use the filter directly:

```python
import numpy as np
from vehicle_fusion import Tuning, VehicleFilter

tuning = Tuning(gps_noise=0.6, gps_arm=(1.2, 0.3))      # metres, antenna relative to the rear axle
start = [0, 0, 0, 0, 0, 0, 0]                           # east, north, heading, speed, three sensor errors
vehicle = VehicleFilter(start, np.diag(tuning.start_doubt) ** 2, tuning)

vehicle.imu(gyro=0.01, accel=0.2, dt=0.01)              # every IMU sample
vehicle.wheels(0.02)                                    # when a wheel speed arrives
result = vehicle.gps([1.25, 0.31])                      # when a fix arrives
print(vehicle.mean, result.accepted, result.surprise)
```

| File | What is in it |
|---|---|
| [`core.py`](src/vehicle_fusion/core.py) | The two Kalman steps, independent of any vehicle |
| [`vehicle.py`](src/vehicle_fusion/vehicle.py) | Motion and sensor models with their derivatives, and the filter |
| [`simulate.py`](src/vehicle_fusion/simulate.py) | A yard drive, imperfect sensors and faults on demand |
| [`fuse.py`](src/vehicle_fusion/fuse.py) | Settings, and running a recording through the filter |
| [`checks.py`](src/vehicle_fusion/checks.py) | Accuracy, and whether the confidence is justified |

## Why you can believe the numbers

<img src="docs/figures/honesty.png" width="100%" alt="Average scaled error over 40 drives: this filter stays near 7, inside the expected band, while a filter told that the gyro offset never drifts climbs far above it">

A small error is not enough. A filter that claims 1 cm while it is 10 cm off is dangerous even though 10 cm is a good result. So the tests check both:

- For a linear problem the filter matches a least-squares solution of the whole history at once.
- Every hand-derived slope is compared with brute-force nudging.
- Over 25 drives with a GPS blackout, the error is as large as the filter says it is, and a badly tuned filter is caught by the same check.
- The filter gets the same answer when the true path is deleted, so it cannot be peeking.
- All eight chapters run from top to bottom.
- The browser version is the same filter in JavaScript, and a test holds it to the Python one.

**Limits.** This is for learning and prototyping, not for a safety function. It is planar, assumes no side slip and expects readings to arrive on time. [Chapter 8](course/08_where_it_breaks.ipynb) shows what happens when they do not.

## Read more

- Roger Labbe, [Kalman and Bayesian Filters in Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python): a complete free book, and the place to go next.
- Tim Barfoot, *State Estimation for Robotics*: the rigorous version, including rotation in 3D.

More filters here: [Extended Kalman Filter](https://github.com/sharathsrini/Extended-Kalman-Filter-for-Sensor-Fusion) for lidar and radar in C++, and [Particle Filter](https://github.com/sharathsrini/Particle-Filter) for when the belief is not a single hill.

## Questions and corrections

Found a mistake, or a step that made no sense? [Open an issue](https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion/issues) and say which chapter. If you use this in teaching or research, the *Cite this repository* button has the reference.

## Licence

The package, course, playground and docs are [MIT](LICENSE). Everything in [`archive/`](archive) keeps the terms stated there.

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
