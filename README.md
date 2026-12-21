<p align="center"><img src="assets/banner.svg" width="100%" alt="Kalman Filter for Sensor Fusion: Predict, measure, correct: one good estimate from noisy sensors"></p>

<p align="center"><a href="https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion/actions/workflows/run.yml/badge.svg" alt="Run the notebooks"></a></p>

A Kalman filter keeps a running best guess of where something is and how sure it is. Each time step it **predicts** where the object should be from a motion model, then **corrects** that guess with a noisy sensor reading, trusting whichever of the two is less uncertain. This repo builds that idea up from a single bell curve to fusing an accelerometer with GPS.

> The notebooks are the course. This page tells you which one to open, what you will see, and where the equations live.

### Start here

| Open | What you learn | Time |
|---|---|---|
| [`Kalman_Filter.ipynb`](Kalman_Filter.ipynb) | 1D intuition with Gaussians, then a 2D constant-velocity filter written out matrix by matrix | 30 min |
| [`Kalman_Filter_input.ipynb`](Kalman_Filter_input.ipynb) | The same filter fed with your own measurement series | 15 min |
| [`Multisensor+Data+Fusion+with+acceleration+and+position.ipynb`](Multisensor+Data+Fusion+with+acceleration+and+position.ipynb) | Fusing a 10 Hz IMU with 1 Hz GPS using a constant-acceleration model | 30 min |
| [`Multi_Dimensional_Kalman_Filter.py`](Multi_Dimensional_Kalman_Filter.py) | The 2D filter as a plain script, no notebook needed | 5 min |
| [`Localization.py`](Localization.py) | Histogram (grid) localisation: the discrete cousin of the Kalman filter | 10 min |

### The loop in one picture

```mermaid
flowchart LR
    X0(["State x, uncertainty P"]) --> P["Predict<br/>x = A·x<br/>P = A·P·Aᵀ + Q"]
    P --> M{{"New sensor reading z"}}
    M --> K["Kalman gain<br/>K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹"]
    K --> U["Correct<br/>x = x + K·(z − H·x)<br/>P = (I − K·H)·P"]
    U --> X0
```

`Q` is how much you distrust your motion model, `R` is how much you distrust the sensor, and the gain `K` is the dial between them.

### 1D: why two noisy numbers beat one

The first notebook walks through one dimension with plots at every step.

<table>
<tr><td width="50%" align="center"><img src="output_9_0.png" width="100%" alt="Start: a wide belief about position"><br><sub>Start: a wide belief about position</sub></td><td width="50%" align="center"><img src="output_17_0.png" width="100%" alt="After moving: the belief spreads out"><br><sub>After moving: the belief spreads out</sub></td></tr>
<tr><td width="50%" align="center"><img src="output_20_0.png" width="100%" alt="A sensor reading with its own noise"><br><sub>A sensor reading with its own noise</sub></td><td width="50%" align="center"><img src="output_24_0.png" width="100%" alt="Correction: belief and reading fuse into a sharper curve"><br><sub>Correction: belief and reading fuse into a sharper curve</sub></td></tr>
</table>

The fused curve is always narrower than either input. That is the whole point: combining a prediction and a measurement leaves you more certain than either one alone.

### 2D: tracking position and velocity

The state is $x = [x,\ y,\ \dot x,\ \dot y]^T$ with a constant-velocity model, so the dynamics matrix moves position by `velocity × dt`. The notebook builds `A`, `H`, `P`, `Q` and `R` one cell at a time and plots each so you can see what the numbers mean.

<table>
<tr><td width="50%" align="center"><img src="output_38_0.png" width="100%" alt="Covariance P: how unsure each state is"><br><sub>Covariance P: how unsure each state is</sub></td><td width="50%" align="center"><img src="output_54_2.png" width="100%" alt="Noisy measurements fed to the filter"><br><sub>Noisy measurements fed to the filter</sub></td></tr>
<tr><td width="50%" align="center"><img src="output_62_0.png" width="100%" alt="Estimated state over time"><br><sub>Estimated state over time</sub></td><td width="50%" align="center"><img src="output_63_0.png" width="100%" alt="Estimate converging as P shrinks"><br><sub>Estimate converging as P shrinks</sub></td></tr>
</table>

### IMU plus GPS

The multisensor notebook extends the state to $[x,\ y,\ \dot x,\ \dot y,\ \ddot x,\ \ddot y]^T$. The accelerometer arrives at 10 Hz and GPS at 1 Hz, so on nine steps out of ten the filter only has acceleration to correct with, and every tenth step position snaps it back. This is the same pattern used on real vehicles where a fast inertial sensor fills the gaps between slow absolute fixes.

### Rerun on every push

GitHub Actions runs all three notebooks from a fresh kernel on every push with [`ci/run_notebooks.py`](ci/run_notebooks.py) and saves every figure they draw in [`results/`](results). These come from the latest run:

<table>
<tr>
<td width="50%" align="center"><img src="results/Kalman_Filter/figure_06.png" width="100%" alt="Five predict and correct steps of the 1D filter"><br><sub>1D filter: each correction (sharp peak) is narrower than the prediction before it</sub></td>
<td width="50%" align="center"><img src="results/Multisensor/figure_03.png" width="100%" alt="Uncertainty of position and velocity in the IMU plus GPS filter"><br><sub>IMU plus GPS: uncertainty in the covariance matrix rises, then settles as GPS fixes arrive</sub></td>
</tr>
</table>

The IMU plus GPS notebook must run cleanly or the run fails. Both `Kalman_Filter` notebooks end with a few exploratory cells that fail on a fresh kernel; they are listed in [`results/summary.md`](results/summary.md) rather than hidden.

### Run it

```bash
git clone https://github.com/sharathsrini/Kalman-Filter-for-Sensor-Fusion.git
cd Kalman-Filter-for-Sensor-Fusion
pip install -r ci/requirements.txt jupyter   # Python 3.8; library versions the notebooks expect
jupyter notebook Kalman_Filter.ipynb
```

The `Dockerfile`, `environment.yml` and `run_jupyter.sh` are an older conda setup from the course this started in; plain `pip` as above is quicker.

### Also in this repo

Files kept from the same period that are not about Kalman filters: `Hybrid_Astar_Cart.ipynb` and the `Test_heuristic` notebooks (a Hybrid A* path planner, developed further in [Path Planning For Autonomous Vehicles](https://github.com/sharathsrini/Path-Planning-For-Autonomous-Vehicles)), and `lab.ipynb`, `solutions.ipynb` and `image/` from a TensorFlow lab.

### Going further

- [Extended Kalman Filter](https://github.com/sharathsrini/Extended-Kalman-Filter-for-Sensor-Fusion): the nonlinear version, fusing lidar and radar in C++.
- [Particle Filter](https://github.com/sharathsrini/Particle-Filter): when the belief is not a single bell curve.
- [All About Filters](https://github.com/sharathsrini/All-About-Filters): an EKF localisation simulation in Python.

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
