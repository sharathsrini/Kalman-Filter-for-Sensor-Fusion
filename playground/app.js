import { TUNING, VehicleFilter, wrap } from './fusion.js';

const $ = (id) => document.getElementById(id);
const DT = 0.01, SKY = '#6ea0ff', AMBER = '#ffb400', RED = '#ff6a5e', INK = '#e8ecf3';
const HALL = { x: 22, y: 34, w: 44, h: 17 };             // no GPS under this roof
const ROUTE = [[-46, -26], [-10, -28], [30, -26], [52, -16], [56, 8], [50, 34], [44, 42], [10, 42], [-14, 42], [-30, 34], [-34, 14], [-50, 6], [-56, -10]];
const RACKS = [[-14, -12, 34, 6], [-14, 2, 34, 6], [-14, 16, 34, 6]];
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

let s, view = { x: 0, y: 0, z: 10 }, running = true, speed = 1, last = 0, debt = 0;
const on = { gate: true, learn: true, gps: true, slip: false };

function reset() {
  const start = [-46, -26, Math.atan2(-2, 36), 0];
  const side = Math.random() < 0.5 ? -1 : 1;
  s = {
    time: 0, step: 0, leg: 1, goal: null, goalUntil: 0, truth: [...start], dead: [...start],
    turn: 0, push: 0, faults: [side * (0.006 + 0.004 * Math.random()), 0.05 * gauss(), side * 0.025], wheel: 0,
    filter: new VehicleFilter([start[0] + 0.8, start[1] - 0.6, start[2] + 0.08, 0, 0, 0, 0], TUNING),
    fixes: [], trail: [], history: [], fake: false, refused: 0, inHall: false,
  };
  applyLearning();
  view.x = start[0]; view.y = start[1];
  say('It drives its round on its own. Block GPS or fake a fix, and watch the blue truck.');
}

function applyLearning() {
  const f = s.filter;
  for (let i = 4; i < 7; i++) {
    for (let j = 0; j < 7; j++) f.P[i][j] = f.P[j][i] = 0;
    if (on.learn) f.P[i][i] = TUNING.startDoubt[i] ** 2; else f.x[i] = 0;
  }
  f.t.wander = on.learn ? TUNING.wander : [0, 0, 0];
}

function drive() {
  const [x, y, h, v] = s.truth;
  let aim = s.goal, cruise = 4.2;
  if (aim) {
    const left = Math.hypot(aim[0] - x, aim[1] - y);
    if (left < 2 || s.time > s.goalUntil) { s.goal = null; s.leg = nearestLeg(x, y); }
    cruise = Math.min(4.2, 0.8 + left * 0.35);
  }
  if (!s.goal) {
    aim = ROUTE[s.leg];
    if (Math.hypot(aim[0] - x, aim[1] - y) < 9) s.leg = (s.leg + 1) % ROUTE.length;
  }
  const off = wrap(Math.atan2(aim[1] - y, aim[0] - x) - h);
  const wantTurn = Math.max(-0.45, Math.min(0.45, off * 0.8)) * Math.min(1, v / 1.5);
  const slow = Math.abs(off) > 1 ? 1.8 : cruise;
  s.turn += (wantTurn - s.turn) * 0.03;
  s.push += (Math.max(-1, Math.min(0.7, slow - v)) - s.push) * 0.05;
}

function nearestLeg(x, y) {
  let best = 0, d = Infinity;
  ROUTE.forEach((p, i) => { const q = Math.hypot(p[0] - x, p[1] - y); if (q < d) { d = q; best = i; } });
  return (best + 1) % ROUTE.length;
}

function roll(pose, turn, v) {
  const mid = pose[2] + 0.5 * turn * DT;
  pose[0] += v * Math.cos(mid) * DT; pose[1] += v * Math.sin(mid) * DT; pose[2] = wrap(pose[2] + turn * DT);
}

function tick() {
  drive();
  const p = s.truth, f = s.filter, [bg, ba, scale] = s.faults;
  roll(p, s.turn, p[3] + 0.5 * s.push * DT);
  p[3] += s.push * DT;
  s.step++; s.time += DT;

  const gyro = s.turn + bg + TUNING.gyroNoise * gauss();
  f.imu(gyro, s.push + ba + TUNING.accelNoise * gauss(), DT);
  if (s.step % 5 === 0) {
    s.wheel = p[3] * (1 + scale) + TUNING.wheelNoise * gauss() + (on.slip ? 1.6 + 0.3 * gauss() : 0);
    f.wheels(s.wheel);
  }
  roll(s.dead, gyro, s.wheel);

  const inside = p[0] > HALL.x - HALL.w / 2 && p[0] < HALL.x + HALL.w / 2 && Math.abs(p[1] - HALL.y - HALL.h / 2) < HALL.h / 2;
  if (inside !== s.inHall) {
    s.inHall = inside;
    if (on.gps) say(inside ? 'Under the roof there is no GPS. The blue ring grows: it knows it is guessing.' : 'GPS is back. The ring shrinks and the blue truck snaps into place.');
  }
  if (s.step % 20 === 0) measureGps(inside);
  if (s.step % 10 === 0) record();
}

function measureGps(inside) {
  const forced = s.fake;
  if (!forced && (inside || !on.gps)) return;
  const [x, y, h] = s.truth, c = Math.cos(h), d = Math.sin(h), [ax, ay] = TUNING.arm;
  const fix = [x + c * ax - d * ay + TUNING.gpsNoise * gauss(), y + d * ax + c * ay + TUNING.gpsNoise * gauss()];
  if (forced) {
    const away = Math.random() * 2 * Math.PI;
    fix[0] += 13 * Math.cos(away); fix[1] += 13 * Math.sin(away);
    s.fake = false;
  }
  const before = [s.filter.x[0], s.filter.x[1]];
  const ok = s.filter.gps(fix);
  s.fixes.push({ at: fix, ok, time: s.time, forced });
  if (s.fixes.length > 60) s.fixes.shift();
  if (forced) {
    const jump = Math.hypot(s.filter.x[0] - before[0], s.filter.x[1] - before[1]);
    say(ok ? `It believed the fake and jumped ${jump.toFixed(1)} m.` : 'Refused. A fix 13 m away is far more surprising than its own doubt allows.');
  }
  if (s.filter.admittedLost) say('Fifteen refusals in a row. It stops blaming GPS, admits it is lost, and starts listening again.');
}

function gap() { return Math.hypot(s.filter.x[0] - s.truth[0], s.filter.x[1] - s.truth[1]); }
function doubt() { return Math.sqrt(s.filter.P[0][0] + s.filter.P[1][1]); }
function record() {
  s.history.push([gap(), doubt()]);
  if (s.history.length > 400) s.history.shift();
  if (s.step % 30 === 0) { s.trail.push([s.truth[0], s.truth[1], s.filter.x[0], s.filter.x[1]]); if (s.trail.length > 90) s.trail.shift(); }
}

// ------------------------------------------------------------------ drawing
const map = $('map'), g = map.getContext('2d'), chart = $('chart'), q = chart.getContext('2d');
function fit(canvas, ctx) {
  const r = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
  ctx.setTransform(r, 0, 0, r, 0, 0);
  return [w, h];
}

function draw() {
  const [w, h] = fit(map, g), x = s.filter.x, t = s.truth;
  const apart = gap(), small = Math.min(w, h);
  const zoom = Math.min(small < 480 ? 9 : 13, (small * 0.36) / Math.max(apart * 0.6, 1));
  view.z += (Math.max(zoom, 2.2) - view.z) * 0.06;
  view.x += ((t[0] * 0.6 + x[0] * 0.4) - view.x) * 0.08; view.y += ((t[1] * 0.6 + x[1] * 0.4) - view.y) * 0.08;
  const X = (a) => w / 2 + (a - view.x) * view.z, Y = (a) => h / 2 - (a - view.y) * view.z;

  g.fillStyle = '#0b0e13'; g.fillRect(0, 0, w, h);
  g.strokeStyle = 'rgba(255,255,255,.045)'; g.lineWidth = 1; g.beginPath();
  const left = Math.floor((view.x - w / 2 / view.z) / 10) * 10, low = Math.floor((view.y - h / 2 / view.z) / 10) * 10;
  for (let a = left; X(a) < w; a += 10) { g.moveTo(X(a), 0); g.lineTo(X(a), h); }
  for (let a = low; Y(a) > 0; a += 10) { g.moveTo(0, Y(a)); g.lineTo(w, Y(a)); }
  g.stroke();
  g.fillStyle = 'rgba(255,255,255,.06)';
  RACKS.forEach(([a, b, c, d]) => g.fillRect(X(a), Y(b + d), c * view.z, d * view.z));

  g.lineCap = g.lineJoin = 'round';
  line(s.trail.map((p) => [X(p[0]), Y(p[1])]), 'rgba(232,236,243,.32)', 5);
  line(s.trail.map((p) => [X(p[2]), Y(p[3])]), 'rgba(110,160,255,.8)', 1.8);

  s.fixes.forEach((f) => {
    const age = s.time - f.time;
    if (age > (f.ok ? 6 : 9)) return;
    g.globalAlpha = 1 - age / (f.ok ? 6 : 9);
    const [a, b] = [X(f.at[0]), Y(f.at[1])];
    if (f.ok) { g.fillStyle = f.forced ? RED : '#9aa6ba'; g.beginPath(); g.arc(a, b, f.forced ? 5 : 2.4, 0, 7); g.fill(); } else {
      g.strokeStyle = RED; g.lineWidth = 2.4; g.beginPath(); g.moveTo(a - 5, b - 5); g.lineTo(a + 5, b + 5); g.moveTo(a + 5, b - 5); g.lineTo(a - 5, b + 5); g.stroke();
    }
    g.globalAlpha = 1;
  });

  truck(X(s.dead[0]), Y(s.dead[1]), s.dead[2], AMBER, false);
  truck(X(t[0]), Y(t[1]), t[2], INK, true);
  if (apart > 3) { g.setLineDash([5, 6]); line([[X(t[0]), Y(t[1])], [X(x[0]), Y(x[1])]], 'rgba(255,255,255,.4)', 1.2); g.setLineDash([]); }
  ring(X(x[0]), Y(x[1]));
  truck(X(x[0]), Y(x[1]), x[2], SKY, false);

  const roof = [X(HALL.x - HALL.w / 2), Y(HALL.y + HALL.h), HALL.w * view.z, HALL.h * view.z];
  g.fillStyle = 'rgba(255,180,0,.09)'; g.fillRect(...roof);
  g.strokeStyle = 'rgba(255,180,0,.5)'; g.lineWidth = 1.5; g.strokeRect(...roof);
  g.fillStyle = 'rgba(255,200,80,.9)'; g.font = '600 13px "Avenir Next","Nunito Sans",sans-serif'; g.fillText('hall, no GPS', roof[0] + 10, roof[1] + roof[3] - 11);
  if (s.goal) { g.strokeStyle = INK; g.lineWidth = 2; g.beginPath(); g.arc(X(s.goal[0]), Y(s.goal[1]), 9, 0, 7); g.stroke(); }
  overview(w);
  drawChart(apart);
}

function line(points, colour, width) {
  if (points.length < 2) return;
  g.strokeStyle = colour; g.lineWidth = width; g.beginPath(); g.moveTo(...points[0]); points.slice(1).forEach((p) => g.lineTo(...p)); g.stroke();
}
function truck(a, b, heading, colour, solid) {
  const z = view.z;
  g.save(); g.translate(a, b); g.rotate(-heading);
  g.beginPath(); g.roundRect(-0.8 * z, -0.95 * z, 3.4 * z, 1.9 * z, 0.35 * z);
  g.globalAlpha = solid ? 1 : 0.28; g.fillStyle = colour; g.fill();
  g.globalAlpha = 1; g.strokeStyle = colour; g.lineWidth = 2; if (!solid) g.stroke();
  g.beginPath(); g.roundRect(1.35 * z, -0.75 * z, 0.75 * z, 1.5 * z, 0.18 * z); g.fillStyle = solid ? '#39414f' : colour; g.globalAlpha = solid ? 1 : 0.6; g.fill();
  g.restore(); g.globalAlpha = 1;
}
function ring(a, b) {
  const P = s.filter.P, m = (P[0][0] + P[1][1]) / 2, d = Math.hypot((P[0][0] - P[1][1]) / 2, P[0][1]);
  const angle = 0.5 * Math.atan2(2 * P[0][1], P[0][0] - P[1][1]);
  g.save(); g.translate(a, b); g.rotate(-angle); g.beginPath();
  g.ellipse(0, 0, Math.max(2 * Math.sqrt(m + d) * view.z, 3), Math.max(2 * Math.sqrt(Math.max(m - d, 0)) * view.z, 3), 0, 0, 7);
  g.fillStyle = 'rgba(110,160,255,.16)'; g.fill(); g.strokeStyle = SKY; g.lineWidth = 1.6; g.stroke(); g.restore();
}
function overview(w) {
  const k = w < 600 ? 0.72 : 1, ox = w - 72 * k - 12, oy = 12 + 42 * k + 6, X = (a) => ox + a * k, Y = (a) => oy - (a - 8) * k;
  g.fillStyle = 'rgba(17,22,30,.85)'; g.strokeStyle = 'rgba(255,255,255,.12)'; g.lineWidth = 1;
  g.beginPath(); g.roundRect(ox - 66 * k, oy - 46 * k, 132 * k, 92 * k, 8); g.fill(); g.stroke();
  g.fillStyle = 'rgba(255,180,0,.25)'; g.fillRect(X(HALL.x - HALL.w / 2), Y(HALL.y + HALL.h), HALL.w * k, HALL.h * k);
  g.strokeStyle = 'rgba(255,255,255,.2)'; g.beginPath(); ROUTE.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); g.closePath(); g.stroke();
  [[s.dead, AMBER], [s.truth, INK], [s.filter.x, SKY]].forEach(([p, c]) => {
    const a = Math.max(ox - 62 * k, Math.min(ox + 62 * k, X(p[0]))), b = Math.max(oy - 42 * k, Math.min(oy + 42 * k, Y(p[1])));
    g.fillStyle = c; g.beginPath(); g.arc(a, b, 3, 0, 7); g.fill();
  });
}
function drawChart(apart) {
  const [w, h] = fit(chart, q), top = Math.max(1, ...s.history.map((p) => Math.max(p[0], Math.min(p[1], 40)))) * 1.1;
  q.clearRect(0, 0, w, h);
  q.strokeStyle = 'rgba(255,255,255,.12)'; q.lineWidth = 1; q.beginPath(); q.moveTo(0, h - 0.5); q.lineTo(w, h - 0.5); q.stroke();
  [[1, '#c5ccd8', [4, 4], 1.4], [0, SKY, [], 2.2]].forEach(([k, c, dash, lw]) => {
    q.setLineDash(dash); q.strokeStyle = c; q.lineWidth = lw; q.beginPath();
    s.history.forEach((p, i) => { const a = w - (s.history.length - i) * (w / 400), b = h - 2 - (Math.min(p[k], top) / top) * (h - 6); if (i) q.lineTo(a, b); else q.moveTo(a, b); });
    q.stroke();
  });
  q.setLineDash([]);
  q.fillStyle = '#8b94a5'; q.font = '12px "JetBrains Mono",monospace'; q.fillText(`${top.toFixed(top < 10 ? 1 : 0)} m`, 0, 11);
  $('real').textContent = `${apart.toFixed(apart < 10 ? 2 : 1)} m`; $('claim').textContent = `${doubt().toFixed(doubt() < 10 ? 2 : 1)} m`;
}
const say = (text) => { $('says').textContent = text; };

// ------------------------------------------------------------------ controls
$('gps').onclick = (e) => {
  on.gps = !on.gps; e.currentTarget.setAttribute('aria-pressed', !on.gps); e.currentTarget.textContent = on.gps ? 'Block GPS' : 'Unblock GPS';
  say(on.gps ? 'GPS is back.' : on.learn ? 'No more GPS. It coasts on wheels and gyro, with the errors it has learned taken out. Compare it with the orange truck.' : 'No GPS, and it never learned its sensor errors. Watch it drift while it stays far too sure.');
};
$('fake').onclick = () => { s.fake = true; };
$('slip').onclick = (e) => {
  on.slip = !on.slip; e.currentTarget.setAttribute('aria-pressed', on.slip); e.currentTarget.textContent = on.slip ? 'Stop the spin' : 'Spin the wheels';
  say(on.slip ? 'The wheels claim more speed than the accelerometer felt. It refuses them for as long as it stays sure of its own speed.' : 'The wheels grip again.');
};
$('carry').onclick = () => {
  const away = s.truth[0] > 0 ? Math.PI : 0;
  s.truth[0] += 24 * Math.cos(away); s.truth[1] += s.truth[1] > 8 ? -10 : 10; s.goal = null; s.leg = nearestLeg(s.truth[0], s.truth[1]);
  say(on.gps ? (on.gate ? 'It has not noticed. Every GPS fix now looks like nonsense, so it refuses them. Give it three seconds.' : 'It believes every fix, so GPS drags it along.') : 'Nothing on board can feel that, and GPS is blocked. It is wrong and has no way to know.');
};
const flip = (id, text) => { $(id).onclick = (e) => { on[id] = !on[id]; e.currentTarget.setAttribute('aria-checked', on[id]); if (id === 'gate') s.filter.t.gate = on.gate; else applyLearning(); say(text[on[id] ? 1 : 0]); }; };
flip('gate', ['It now believes everything it hears. Try a fake fix.', 'It checks every reading against its own doubt again.']);
flip('learn', ['It now assumes perfect sensors. Block GPS and see how far that gets it.', 'It is learning its gyro, accelerometer and wheel errors again. That takes half a minute of driving with GPS.']);
$('pause').onclick = (e) => { running = !running; e.currentTarget.textContent = running ? 'Pause' : 'Go on'; };
$('fast').onclick = (e) => { speed = speed === 1 ? 3 : 1; e.currentTarget.setAttribute('aria-pressed', speed > 1); e.currentTarget.textContent = `Speed: ${speed}×`; };
$('again').onclick = () => { const gate = on.gate; reset(); s.filter.t.gate = gate; };
map.onclick = (e) => {
  const r = map.getBoundingClientRect();
  s.goal = [Math.max(-62, Math.min(62, view.x + (e.clientX - r.left - r.width / 2) / view.z)), Math.max(-36, Math.min(54, view.y - (e.clientY - r.top - r.height / 2) / view.z))];
  s.goalUntil = s.time + 25;
  say('On its way.');
};

function frame(now) {
  const passed = Math.min((now - last) / 1000, 0.05); last = now;
  if (running) { debt += passed * speed; while (debt >= DT) { tick(); debt -= DT; } }
  draw();
  requestAnimationFrame(frame);
}
reset();
globalThis.playground = { on, get state() { return s; }, tick, draw, $: $ };       // for tests
if (matchMedia('(prefers-reduced-motion: reduce)').matches) { for (let i = 0; i < 800; i++) tick(); running = false; $('pause').textContent = 'Go on'; }
requestAnimationFrame((t) => { last = t; frame(t); });
