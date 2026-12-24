// The same filter as src/vehicle_fusion, in plain JavaScript for the browser.
// tests/test_playground.py feeds both with one recording and compares them.
// State: east, north, heading, speed, gyro bias, accel bias, wheel scale.

const N = 7;
export const GATE = { 1: 10.827566170662733, 2: 13.815510557964274 }; // chi-squared, 0.999

export const TUNING = {
  gyroNoise: 0.004, accelNoise: 0.08, wheelNoise: 0.05, gpsNoise: 0.6, arm: [1.2, 0.3],
  wander: [1e-4, 1e-3, 1e-4], gate: true, patience: 15, lostPosition: 30, lostHeading: 0.5,
  startDoubt: [1, 1, 0.1, 0.1, 0.006, 0.06, 0.02],
};

export const wrap = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));
const zeros = () => Array.from({ length: N }, () => new Float64Array(N));

export class VehicleFilter {
  constructor(start, tuning = {}) {
    this.t = { ...TUNING, ...tuning };
    this.x = Float64Array.from(start);
    this.P = zeros();
    this.t.startDoubt.forEach((d, i) => { this.P[i][i] = d * d; });
    this.refusals = 0;
  }

  imu(gyro, accel, dt) {
    const { x, t } = this;
    const turn = gyro - x[4], push = accel - x[5];
    const h = x[2] + 0.5 * turn * dt, v = x[3] + 0.5 * push * dt;
    const c = Math.cos(h), s = Math.sin(h);
    const G = [[-0.5 * v * s * dt * dt, 0.5 * c * dt * dt], [0.5 * v * c * dt * dt, 0.5 * s * dt * dt], [dt, 0], [0, dt]];
    const F = zeros();
    for (let i = 0; i < N; i++) F[i][i] = 1;
    F[0][2] = -v * s * dt; F[1][2] = v * c * dt; F[0][3] = c * dt; F[1][3] = s * dt;
    for (let i = 0; i < 4; i++) { F[i][4] -= G[i][0]; F[i][5] -= G[i][1]; }

    const FP = multiply(F, this.P), P = zeros();
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      let sum = 0;
      for (let k = 0; k < N; k++) sum += FP[i][k] * F[j][k];
      P[i][j] = sum;
    }
    const qg = t.gyroNoise ** 2, qa = t.accelNoise ** 2;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) P[i][j] += G[i][0] * qg * G[j][0] + G[i][1] * qa * G[j][1];
    t.wander.forEach((w, i) => { P[4 + i][4 + i] += w * w * dt; });
    this.P = symmetric(P);

    x[0] += v * c * dt; x[1] += v * s * dt; x[2] = wrap(x[2] + turn * dt); x[3] += push * dt;
  }

  wheels(reading) {
    const { x, t } = this;
    const H = [new Float64Array(N)];
    H[0][3] = 1 + x[6]; H[0][6] = x[3];
    return this.#correct([reading - x[3] * (1 + x[6])], H, t.wheelNoise ** 2);
  }

  gps(fix) {
    const { x, t } = this, [ax, ay] = t.arm, c = Math.cos(x[2]), s = Math.sin(x[2]);
    const H = [new Float64Array(N), new Float64Array(N)];
    H[0][0] = 1; H[1][1] = 1; H[0][2] = -s * ax - c * ay; H[1][2] = c * ax - s * ay;
    const gap = [fix[0] - (x[0] + c * ax - s * ay), fix[1] - (x[1] + s * ax + c * ay)];
    const accepted = this.#correct(gap, H, t.gpsNoise ** 2);
    this.refusals = accepted ? 0 : this.refusals + 1;
    this.admittedLost = false;
    if (t.patience && this.refusals >= t.patience) {
      this.P[0][0] += t.lostPosition ** 2; this.P[1][1] += t.lostPosition ** 2; this.P[2][2] += t.lostHeading ** 2;
      this.refusals = 0;
      this.admittedLost = true;
    }
    return accepted;
  }

  #correct(gap, H, r) {
    const m = gap.length, { P } = this;
    const cross = Array.from({ length: N }, (_, i) => H.map((row) => row.reduce((a, b, k) => a + P[i][k] * b, 0)));
    const S = H.map((row, a) => H.map((_, b) => row.reduce((sum, hv, k) => sum + hv * cross[k][b], 0) + (a === b ? r : 0)));
    const inv = m === 1 ? [[1 / S[0][0]]] : invert2(S);
    let surprise = 0;
    for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) surprise += gap[a] * inv[a][b] * gap[b];
    this.surprise = surprise;
    if (this.t.gate && surprise > GATE[m]) return false;

    const K = cross.map((row) => inv.map((_, b) => row.reduce((sum, value, a) => sum + value * inv[a][b], 0)));
    const A = zeros();
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      A[i][j] = (i === j ? 1 : 0) - K[i].reduce((sum, k, a) => sum + k * H[a][j], 0);
    }
    const AP = multiply(A, P), next = zeros();
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      let sum = 0;
      for (let k = 0; k < N; k++) sum += AP[i][k] * A[j][k];
      for (let a = 0; a < m; a++) sum += K[i][a] * r * K[j][a];
      next[i][j] = sum;
    }
    this.P = symmetric(next);
    for (let i = 0; i < N; i++) this.x[i] += K[i].reduce((sum, k, a) => sum + k * gap[a], 0);
    this.x[2] = wrap(this.x[2]);
    return true;
  }
}

function multiply(A, B) {
  const out = zeros();
  for (let i = 0; i < N; i++) for (let k = 0; k < N; k++) {
    const a = A[i][k];
    if (a !== 0) for (let j = 0; j < N; j++) out[i][j] += a * B[k][j];
  }
  return out;
}

function symmetric(M) {
  for (let i = 0; i < N; i++) for (let j = 0; j < i; j++) M[i][j] = M[j][i] = 0.5 * (M[i][j] + M[j][i]);
  return M;
}

function invert2([[a, b], [c, d]]) {
  const det = a * d - b * c;
  return [[d / det, -b / det], [-c / det, a / det]];
}
