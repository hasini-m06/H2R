// Live 2D -> 3D against the phone's LiDAR, on clips made by prepare.py --truth.
//   node tools/live3d_eval/eval.js TRUTH_DIR VIDEO_TASK_DIR [--dev | --held-out] [--quick] [clip ...]
// 1. Layout: cube-to-zone and zone-to-zone distances against framework/perception/video_task.py (LiDAR + phone pose),
//    an independent measurement. The four corners are clicked with +-2 px of error (at 320 px), DRAWS times. --quick skips it.
// 2. Carried cubes: 3D distance to the LiDAR points in reference.json, next to a fixed 15 cm at the same pixels.
//    Frames, pixels and points are frozen (--freeze, run once on commit a3653a8), so every version is judged on the
//    same ones. Seen: LiDAR at the cube's pixel. Hidden: LiDAR between the thumb, index and middle tips holding it.
//    Points the LiDAR cannot have right are left out (see `clean`); its error on cubes known to lie on the table is printed.
// 3. Hands as shipped: 3D distance of the index, middle and ring knuckles to the LiDAR (1 cm under the skin).
// Only frames where the LiDAR still puts the table within 2 cm of where it started count for 2 and 3, and none in a clip
// whose table fit was poor.
// "live" is the estimate at that moment; "recording" is the pass over the whole clip.
const fs = require('fs'), os = require('os'), path = require('path'), { execFile } = require('child_process');
for (const f of ['world', 'lift3d', 'live3d']) require(`../../web/core/${f}.js`);
const CR = globalThis.CR, V = CR.live3d;
// Fixed before the method was changed: in name order, alternately, within overhead clips, front clips with usable LiDAR,
// and the rest. Tune on `dev` only. Versions up to a3653a8 were tuned on all 18, so held-out is only new since then.
const SPLIT = {
  dev: ['Top_1', 'Top_3', 'Top_5', 'Top_7', 'Top_File_000', 'Front_File_000', 'Front_File_001', 'Front_File_002', 'Front_File_005', 'Side_File_000'],
  'held-out': ['Top_2', 'Top_4', 'Top_6', 'Top_8', 'Front_File_006', 'Front_File_003', 'Front_File_004', 'Front_File_007'],
};
const args = process.argv.slice(2), flag = (f) => args.includes(f), [dir, taskDir, ...only] = args.filter((a) => !a.startsWith('--'));
if (!taskDir) throw new Error('usage: eval.js TRUTH_DIR VIDEO_TASK_DIR [--dev | --held-out] [--quick] [clip ...]');
const REFERENCE = path.join(__dirname, 'reference.json');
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

const exact = { range: () => 0 }, half = V.DEFAULTS.cube / 2, gap = (p, g) => Math.hypot(p.x - g.x, p.z - g.z, p.h - g.h);
const usable = (c, k) => c.table_inliers >= 0.7 && Math.abs(c.table_drift_m[k]) <= 0.02;
const sheet = (c) => V.calibrate(corners(c, SHEETS['A4 sheet'], exact), SHEETS['A4 sheet'], c.w, c.h);

// Left out: points under the table or far from the same cube's neighbours in time, where the LiDAR lost the hand or cube.
function clean(rows) {
  return rows.filter((r) => {
    const near = rows.filter((q) => q.color === r.color && Math.abs(q.k - r.k) <= 3).map((q) => q.h);
    return r.h > -0.03 && Math.abs(r.h - pct(near, 0.5)) < 0.06;
  });
}

function freeze(c) {
  const rows = [], r4 = (v) => +v.toFixed(4);
  run(c, sheet(c), (s, k) => {
    if (s.cameraMoved || !usable(c, k)) return;
    for (const [color, q] of Object.entries(s.cubes)) {
      if (q.state !== 'carried') continue;
      const grips = c.hands[k].map(({ landmarks: l }) => [0, 1].map((i) => ((l[4][i] + l[8][i] + l[12][i]) / 3) * [c.w, c.h][i]));
      const [u, v] = q.stale ? grips.sort((a, b) => Math.hypot(a[0] - q.uv[0], a[1] - q.uv[1]) - Math.hypot(b[0] - q.uv[0], b[1] - q.uv[1]))[0] || [] : q.uv;
      const g = u > 3 && v > 3 && u < c.w - 4 && v < c.h - 4 && lidar(c, k, u, v, half);
      if (g) rows.push({ k, color, hidden: q.stale, u: r4(u), v: r4(v), x: r4(g.x), z: r4(g.z), h: r4(g.h) });
    }
  });
  return clean(rows);
}

function score(c, rows) {
  const cal = sheet(c), got = { seen: [], hidden: [], seenAll: [], hiddenAll: [], fixed: [], fixedHidden: [], hand: [], handAll: [], floor: [] }, at = {}, knuckles = [];
  let tracker, used = 0, missed = 0;
  const states = [];
  const out = run(c, cal, (s, k, tr) => {
    tracker = tr;
    states.push(s);
    if (s.cameraMoved || !usable(c, k)) return;
    used++;
    at[k] = Object.fromEntries(Object.entries(s.cubes).map(([color, q]) => [color, q.pos]));
    for (const q of Object.values(s.cubes)) { const g = q.state === 'rest' && !q.stale && lidar(c, k, ...q.uv, half); if (g) got.floor.push(Math.abs(g.h - half)); }
    c.hands[k].forEach(({ landmarks: l }, j) => {
      const g = [5, 9, 13].map((i) => { const [u, v] = [l[i][0] * c.w, l[i][1] * c.h], p = u > 3 && v > 3 && u < c.w - 4 && v < c.h - 4 && lidar(c, k, u, v, 0.01); return p && p.h > 0.02 && { ...p, i }; }).filter(Boolean);
      for (const p of g) if (Math.abs(p.h - pct(g.map((q) => q.h), 0.5)) < 0.06) { knuckles.push({ k, j, p }); if (s.hands[j]) got.hand.push(gap(s.hands[j][p.i], p)); }
    });
  });
  const whole = tracker.finish(states);
  for (const r of rows) {
    const p = at[r.k]?.[r.color], q = whole[r.k].cubes[r.color]?.pos;
    if (p) got[r.hidden ? 'hidden' : 'seen'].push(gap(p, r)); else missed++;
    if (q) got[r.hidden ? 'hiddenAll' : 'seenAll'].push(gap(q, r));
    got[r.hidden ? 'fixedHidden' : 'fixed'].push(gap(V.onPlane(cal, r.u, r.v, 0.15), r));
  }
  for (const { k, j, p } of knuckles) if (whole[k].hands[j]) got.handAll.push(gap(whole[k].hands[j][p.i], p));
  return { got, missed, out, scored: used >= 0.5 * c.n || out.cameraMoved, used };
}

function layout(c) {
  const line = [];
  if (!c.task || flag('--quick')) return line;
  const r = CR.world.rng(1);
  for (const [label, size] of Object.entries(SHEETS)) {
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
  return line;
}

const say = (a) => (a.length ? `${cm(a)} (${a.length})` : 'none');
const table = (g) => [`cube seen:   live ${say(g.seen)}, recording ${say(g.seenAll)}, fixed 15 cm ${say(g.fixed)}`, `cube hidden: live ${say(g.hidden)}, recording ${say(g.hiddenAll)}, fixed 15 cm ${say(g.fixedHidden)}`,
  `knuckles:    live ${say(g.hand)}, recording ${say(g.handAll)}`, `LiDAR height on resting cubes, off by ${say(g.floor)}`];

function one(name) {
  const c = load(name);
  if (flag('--freeze')) return { rows: freeze(c) };
  const { got, missed, out, scored, used } = score(c, JSON.parse(fs.readFileSync(REFERENCE))[name] || []);
  const line = [...layout(c), ...(scored ? table(got) : [`NOT SCORED: LiDAR unusable (${(100 * c.table_inliers).toFixed(0)}% of points on the fitted table, ${used} of ${c.n} frames steady)`])];
  if (missed) line.push(`${missed} reference points without an estimate`);
  line.push(`moves: ${out.events.filter((e) => e.type === 'place').map((e) => e.color).join(', ') || 'none placed'}${out.cameraMoved ? ' CAMERA MOVED: stopped' : ''}`);
  return { got: scored ? got : null, text: [`${name} (phone moved ${(100 * c.camera_moved_m).toFixed(0)} cm, turned ${c.camera_turned_deg.toFixed(0)} deg)`, ...line].join('\n  ') };
}

async function main() {
  const parts = flag('--dev') ? ['dev'] : flag('--held-out') ? ['held-out'] : Object.keys(SPLIT), todo = parts.flatMap((p) => SPLIT[p]).filter((n) => !only.length || only.includes(n));
  const results = {}, queue = todo.slice();
  // one process per clip: a full run is 8 minutes of work
  await Promise.all(Array.from({ length: os.availableParallelism() }, async () => {
    for (let name; (name = queue.shift());) {
      const { stdout } = await new Promise((ok, fail) => execFile(process.execPath, [__filename, dir, taskDir, name, '--one', ...args.filter((a) => a.startsWith('--'))], { maxBuffer: 1e9 }, (err, stdout) => (err ? fail(err) : ok({ stdout }))));
      results[name] = JSON.parse(stdout);
    }
  }));
  if (flag('--freeze')) return fs.writeFileSync(REFERENCE, `{\n${todo.map((n) => `${JSON.stringify(n)}: [\n${results[n].rows.map((r) => JSON.stringify(r)).join(',\n')}]`).join(',\n')}\n}\n`);
  for (const part of parts) {
    const all = todo.filter((n) => SPLIT[part].includes(n)), scored = all.filter((n) => results[n].got);
    console.log(`==== ${part} ====\n${all.map((n) => results[n].text).join('\n')}`);
    const pool = {};
    for (const n of scored) for (const [key, list] of Object.entries(results[n].got)) pool[key] = [...(pool[key] || []), ...list];
    if (scored.length) console.log([`${part}, all ${scored.length} scored clips together, cm med/p90 (n)`, ...table(pool)].join('\n  '));
  }
}
if (flag('--one')) console.log(JSON.stringify(one(only[0])));
else main();
