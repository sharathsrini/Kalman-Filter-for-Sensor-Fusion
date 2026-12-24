# The maths behind the filter

This page derives every formula in `src/vehicle_fusion`. The [course](../course) explains the ideas; this is the reference.

## 1. State and notation

```math
x = (e,\ n,\ \psi,\ v,\ b_\omega,\ b_a,\ \kappa)
```

| symbol | name in code | meaning |
|---|---|---|
| $`e, n`$ | `east`, `north` | rear axle centre [m] |
| $`\psi`$ | `heading` | counter-clockwise from east [rad] |
| $`v`$ | `speed` | along the heading [m/s] |
| $`b_\omega, b_a`$ | `gyro_bias`, `accel_bias` | sensor readings at standstill |
| $`\kappa`$ | `wheel_scale` | relative wheel speed error |

The belief is a mean $`\hat x`$ and a covariance $`P`$.

## 2. Prediction, driven by the IMU

The IMU reports $`\tilde\omega = \omega + b_\omega + \eta_\omega`$ and $`\tilde a = a + b_a + \eta_a`$ with independent noise of standard deviation $`\sigma_\omega, \sigma_a`$ per sample. With $`\omega = \tilde\omega - b_\omega`$, $`a = \tilde a - b_a`$ and the midpoint values $`\psi_m = \psi + \tfrac12\omega\Delta t`$, $`v_m = v + \tfrac12 a\Delta t`$:

```math
\begin{aligned}
e' &= e + v_m\cos\psi_m\,\Delta t, & \psi' &= \psi + \omega\,\Delta t,\\
n' &= n + v_m\sin\psi_m\,\Delta t, & v' &= v + a\,\Delta t.
\end{aligned}
```

The three sensor errors keep their value and gain a random walk of variance $`q\,\Delta t`$, where $`\sqrt q`$ is the `..._wander` setting.

**Slopes with respect to the IMU reading,** $`G = \partial x'/\partial(\tilde\omega,\tilde a)`$:

```math
G = \begin{bmatrix}
-\tfrac12 v_m\sin\psi_m\,\Delta t^2 & \tfrac12\cos\psi_m\,\Delta t^2\\
\ \ \tfrac12 v_m\cos\psi_m\,\Delta t^2 & \tfrac12\sin\psi_m\,\Delta t^2\\
\Delta t & 0\\
0 & \Delta t\\
0&0\\0&0\\0&0
\end{bmatrix}
```

**Slopes with respect to the state,** $`F`$. Start from the identity and add

```math
\frac{\partial(e',n')}{\partial\psi} = v_m\Delta t\,(-\sin\psi_m,\ \cos\psi_m),\qquad \frac{\partial(e',n')}{\partial v} = \Delta t\,(\cos\psi_m,\ \sin\psi_m).
```

A bias enters with the opposite sign of the reading it spoils, so the two bias columns receive $`-G`$. No separate derivation is needed.

The covariance becomes

```math
P' = F P F^\top + G\,\mathrm{diag}(\sigma_\omega^2,\sigma_a^2)\,G^\top + \mathrm{diag}(0,0,0,0,q_\omega,q_a,q_\kappa)\,\Delta t.
```

## 3. Measurements

**Wheels.** $`h(x) = v(1+\kappa)`$, so $`H`$ has $`1+\kappa`$ in the speed column and $`v`$ in the scale column. At standstill the second entry is zero: a parked vehicle cannot learn its wheel error.

**GPS.** The antenna sits at $`(\ell_x,\ell_y)`$ in the vehicle frame:

```math
h(x) = \begin{bmatrix}e\\n\end{bmatrix} + \begin{bmatrix}\cos\psi&-\sin\psi\\\sin\psi&\cos\psi\end{bmatrix}\begin{bmatrix}\ell_x\\\ell_y\end{bmatrix},\qquad \frac{\partial h}{\partial\psi} = \begin{bmatrix}-\ell_x\sin\psi-\ell_y\cos\psi\\ \ell_x\cos\psi-\ell_y\sin\psi\end{bmatrix}.
```

## 4. Correction

With innovation $`\nu = z - h(\hat x)`$ and $`S = HPH^\top + R`$:

```math
K = PH^\top S^{-1},\qquad \hat x' = \hat x + K\nu,\qquad P' = (I-KH)P(I-KH)^\top + KRK^\top.
```

**Why this gain.** The covariance expression above holds for *any* gain. Its trace is quadratic in $`K`$, and setting the derivative to zero, $`-2(I-KH)PH^\top + 2KR = 0`$, gives $`K(HPH^\top+R)=PH^\top`$. Using the long form for $`P'`$ keeps it symmetric and positive in floating point. The short form $`(I-KH)P`$ is equal on paper only.

The code never inverts $`S`$. It solves with a Cholesky factor.

## 5. Refusing a reading

If the model holds, $`\nu\sim\mathcal N(0,S)`$, so $`s=\nu^\top S^{-1}\nu`$ follows a chi-squared distribution with as many degrees of freedom as the reading has numbers. A reading is refused when $`s`$ exceeds the quantile at `gate`. At the default 0.999, one honest reading in a thousand is lost.

After `patience` refused GPS fixes in a row the filter widens its own pose covariance by `lost_position` and `lost_heading`. This is a rule of thumb and not part of the probabilistic model.

## 6. Checking the confidence

If $`\hat x`$ and $`P`$ are right, $`\epsilon=(x-\hat x)^\top P^{-1}(x-\hat x)`$ is chi-squared with 7 degrees of freedom. Averaged over $`N`$ independent drives, $`N\bar\epsilon`$ is chi-squared with $`7N`$, which gives the band used in the tests. Values at different times within one drive are *not* independent, so the band is applied across drives and never along time.

## 7. What is not modelled

Side slip, separate errors for the left and right wheel, delayed readings, GPS errors that persist over time, roll and pitch, and large heading doubt at start-up. [Chapter 8](../course/08_where_it_breaks.ipynb) shows what some of these do.
