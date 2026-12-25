// Live 2D -> 3D against the phone's LiDAR, on clips made by prepare.py --truth.
//   node tools/live3d_eval/eval.js TRUTH_DIR VIDEO_TASK_DIR [clip ...]
// 1. Layout: cube-to-zone and zone-to-zone distances against framework/perception/video_task.py (LiDAR + phone pose),
//    an independent measurement. The four corners are clicked with +-2 px of error (at 320 px), DRAWS times.
// 2. Carried cubes: 3D distance to the LiDAR point at the tracked pixel, seen and hidden frames apart, next to a fixed 15 cm.
//    Detection error is therefore not included. The LiDAR's own error on cubes known to lie on the table is printed beside it.
// 3. Hands as shipped: 3D distance of the index, middle and ring knuckles to the LiDAR (1 cm under the skin).
// Only frames where the LiDAR still puts the table within 2 cm of where it started count for 2 and 3, and none in a clip
// whose table fit was poor.
const fs = require('fs'), path = require('path');
for (const f of ['world', 'lift3d', 'live3d']) require(`../../web/core/${f}.js`);
const CR = globalThis.CR, V = CR.live3d;
const [dir, taskDir, ...only] = process.argv.slice(2);
if (!taskDir) throw new Error('usage: eval.js TRUTH_DIR VIDEO_TASK_DIR [clip ...]');
const DRAWS = 20, CLICK_PX = 2 / 320, SHEETS = { 'A4 sheet': [0.297, 0.21], 'one 10.5 cm zone': [0.105, 0.105] };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const pct = (a, p) => (a.length ? a.slice().sort((x, y) => x - y)[Math.floor((a.length - 1) * p)] : NaN);
const cm = (a) => `${(100 * pct(a, 0.5)).toFixed(1)} / ${(100 * pct(a, 0.9)).toFixed(1)}`;

function load(name) {
  const m = JSON.parse(fs.readFileSync(path.join(dir, name + '.json'))), px = m.w * m.h * 4;
  const rgba = fs.readFileSync(path.join(dir, name + '.rgba')), raw = fs.readFileSync(path.join(dir, name + '.depth'));
  const task = path.join(taskDir, name + '.json');
  return { ...m, name, depth: new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)), task: fs.existsSync(task) ? JSON.parse(fs.readFileSync(task)) : null,
    frame: (k) => ({ w: m.w, h: m.h, data: rgba.subarray(k * px, (k + 1) * px) }) };
}

function corners(c, [sx, sz], r) {
  const { o, r: right, w: down } = c.plane, [f, cx, cy] = c.K, e = CLICK_PX * Math.max(c.w, c.h);
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => {
    const p = o.map((v, i) => v + (a * sx * right[i]) / 2 + (b * sz * down[i]) / 2);
    return [(f * p[0]) / p[2] + cx + r.range(-e, e), (f * p[1]) / p[2] + cy + r.range(-e, e)];
  });
}

// LiDAR point in the table frame at a pixel; `inside` = from the seen face to the cube's middle.
function lidar(c, k, u, v, inside) {
  const near = [];
  for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) near.push(c.depth[k * c.w * c.h + Math.round(v + y) * c.w + Math.round(u + x)]);
  const z = pct(near.filter((d) => d > 0.1), 0.25), ray = [(u - c.K[1]) / c.K[0], (v - c.K[2]) / c.K[0], 1], q = ray.map((d, i) => d * (z + inside / Math.hypot(...ray)) - c.plane.o[i]);
  return z ? { x: dot(q, c.plane.r), z: dot(q, c.plane.w), h: dot(q, c.plane.n) } : null;
}

function run(c, cal, each = () => {}) {
  const tr = V.createTracker(cal);
  let out;
  for (let k = 0; k < c.n; k++) each((out = tr.step(c.frame(k), c.hands[k], c.t[k])), k, tr);
  return out;
}

function layoutErrors(c, out) {
  const C = ['red', 'blue', 'yellow'], errs = [], d2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), zone = (k) => out.zones[k] && [out.zones[k].x, out.zones[k].z];
  const placed = out.events.filter((e) => e.type === 'place' && C.includes(e.color));
  for (const [i, a] of C.entries()) {
    const at = placed.filter((e) => e.color === a).at(-1), from = at && out.events.filter((e) => e.color === a && e.type === 'grasp' && e.t < at.t).at(-1);
    if (from && zone(a)) errs.push(Math.abs(d2([from.x, from.z], zone(a)) - d2(c.task.cubes[a], c.task.targets[a])));
    for (const b of C.slice(i + 1)) if (zone(a) && zone(b)) errs.push(Math.abs(d2(zone(a), zone(b)) - d2(c.task.targets[a], c.task.targets[b])));
  }
  const last = Object.fromEntries(placed.map((e) => [e.color, e.t]));
  return { errs, order: C.filter((k) => last[k]).sort((a, b) => last[a] - last[b]).join() === c.task.pick_order.join() };
}

const names = only.length ? only : fs.readdirSync(dir).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5));
for (const name of names) {
  const c = load(name), r = CR.world.rng(1), line = [];
  for (const [label, size] of Object.entries(SHEETS)) {
    if (!c.task) continue;
    const all = [];
    let order = 0, refused = 0, seen = 0;
    for (let i = 0; i < DRAWS; i++) {
      const cal = V.calibrate(corners(c, size, r), size, c.w, c.h);
      if (!cal) { refused++; continue; }
      const { errs, order: same } = layoutErrors(c, run(c, cal));
      all.push(...errs);
      seen += errs.length;
      order += same;
    }
    line.push(`${label}: layout error cm med/p90 ${cm(all)} (${seen} of ${DRAWS * 6} distances), placement order ${order}/${DRAWS}${refused ? `, ${refused} refused` : ''}`);
  }
  const exact = { range: () => 0 }, cal = V.calibrate(corners(c, SHEETS['A4 sheet'], exact), SHEETS['A4 sheet'], c.w, c.h);
  const got = { seen: [], hidden: [], fixed: [], floor: [], hand: [] }, half = V.DEFAULTS.cube / 2;
  let used = 0;
  const out = run(c, cal, (s, k) => {
    if (s.cameraMoved || c.table_inliers < 0.7 || Math.abs(c.table_drift_m[k]) > 0.02) return;
    used++;
    const gap = (p, g) => Math.hypot(p.x - g.x, p.z - g.z, p.h - g.h);
    for (const q of Object.values(s.cubes)) {
      const g = q.state !== 'placed' && lidar(c, k, ...q.uv, half);
      if (!g) continue;
      if (q.state === 'rest') { if (!q.stale) got.floor.push(Math.abs(g.h - half)); continue; }
      got[q.stale ? 'hidden' : 'seen'].push(gap(q.pos, g));
      if (!q.stale) got.fixed.push(gap(V.onPlane(cal, ...q.uv, 0.15), g));
    }
    const raw = c.hands[k];
    if (s.hands.length === raw.length) s.hands.forEach((h, j) => { for (const i of [5, 9, 13]) {
      const [u, v] = [raw[j].landmarks[i][0] * c.w, raw[j].landmarks[i][1] * c.h], g = u > 3 && v > 3 && u < c.w - 4 && v < c.h - 4 && lidar(c, k, u, v, 0.01);
      if (g && g.h > 0.02) got.hand.push(gap(h[i], g));
    } });
  });
  const say = (a) => (a.length ? `${cm(a)} (${a.length})` : 'none');
  line.push(used < 0.5 * c.n && !out.cameraMoved ? `NOT SCORED: LiDAR unusable (${(100 * c.table_inliers).toFixed(0)}% of points on the fitted table, ${used} of ${c.n} frames steady)`
    : `cm med/p90 (n): carried, seen ${say(got.seen)}, fixed height ${say(got.fixed)}, carried, hidden ${say(got.hidden)}, knuckles ${say(got.hand)}, LiDAR height on resting cubes ${say(got.floor)}`);
  line.push(`moves: ${out.events.filter((e) => e.type === 'place').map((e) => e.color).join(', ') || 'none placed'}${out.cameraMoved ? ' CAMERA MOVED: stopped' : ''}`);
  console.log([`${name} (phone moved ${(100 * c.camera_moved_m).toFixed(0)} cm, turned ${c.camera_turned_deg.toFixed(0)} deg)`, ...line].join('\n  '));
}
