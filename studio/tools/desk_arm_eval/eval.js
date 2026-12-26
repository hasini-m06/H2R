// How far the desk arm's links are from the person's right arm, on clips made by prepare.py.
//   node tools/desk_arm_eval/eval.js CACHE_DIR [--clips] [--shoulder-min DEG] [--pivot MM]
// before = the acrylic kit with its position scaling (what the page did), after = the metal arm with "copy my arm".
// link error = angle in 3D between a robot link and the person's bone, both relative to the person's shoulder line.
//   (up/down only) = the same for elevation alone: the one thing a robot link can copy from each bone.
//   commanded = what the servos are asked for; moving = where the simulated servos really are.
//   could be copied = frames where this arm can take the person's pose at all: the table is in the way of a hanging upper arm.
//   arm's own limit = the error left if the tracking were perfect.
// jitter: RMS degrees around a straight line in 1 s windows where the arm hardly moves in the picture.
// lag: the delay that best lines up the base's turn with the person's.
// The options change the two placeholders that matter most, to see how much the answer hangs on them.
const fs = require('fs'), path = require('path');
const CR = require('../../web/core/desk-arm-physics.js');
const { deskArm: D, deskArmMetal: M, deskArmPhysics: KIT } = CR;
const args = process.argv.slice(2), option = (name, usual) => (args.includes(name) ? Number(args.splice(args.indexOf(name), 2)[1]) : usual);
const config = structuredClone(M.CONFIG);
config.joints.find((j) => j.name === 'shoulder').min_deg = option('--shoulder-min', config.joints.find((j) => j.name === 'shoulder').min_deg);
config.arm.pivot_mm = option('--pivot', config.arm.pivot_mm);
const [dir] = args;
if (!dir) throw new Error('usage: eval.js CACHE_DIR [--clips] [--shoulder-min DEG] [--pivot MM]');

// Front_File_002 shows another person and was scored only after everything was fixed. createBody (core/teleop.js) had
// been checked on it before, and fitted on most of the others.
const HELD_OUT = ['Front_File_002'];
const BONE = { upper: 0.27, fore: 0.25, shoulders: 0.34 }, TOO_FAR = 0.25; // m; a truth frame with bones this share off is a LiDAR error
const RAD = Math.PI / 180, SAME_DEG = 2, STILL = 0.012, WINDOW = 30; // picture heights, frames
const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0), len = (a) => Math.hypot(...a), unit = (a) => a.map((v) => v / len(a));
const angle = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(unit(a), unit(b))))) / RAD;
const at = (a, p) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor((a.length - 1) * p)] : NaN), mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const link = (base, lift) => [Math.sin(base * RAD) * Math.cos(lift * RAD), Math.sin(lift * RAD), Math.cos(base * RAD) * Math.cos(lift * RAD)]; // right, up, ahead
const marks = (list) => list.map((p) => p.map(([x, y, z, visibility]) => ({ x, y, z, visibility })));

// The person's bones as [right, up, ahead], or null where the LiDAR cannot be believed.
function truth({ l_shoulder: l, shoulder: s, elbow: e, wrist: w } = {}) {
  if (!l || !s || !e || !w) return null;
  const off = (a, b, want) => Math.abs(len(sub(a, b)) / want - 1) > TOO_FAR;
  if (off(e, s, BONE.upper) || off(w, e, BONE.fore) || off(s, l, BONE.shoulders)) return null;
  const right = unit([s[0] - l[0], s[1] - l[1], 0]), ahead = [-right[1], right[0], 0], into = (v) => [dot(v, right), v[2], dot(v, ahead)]; // world: z up
  return { upper: into(sub(e, s)), fore: into(sub(w, e)) };
}

// Clips without LiDAR: the tracker's own arm, unsmoothed. Not independent (the new control reads the same thing), but it shows
// whether the robot does what was tracked when the arm is raised, as at a webcam; the LiDAR clips all have it hanging.
function tracked(clip) {
  const body = CR.teleop.createBody(), bone = (a, b) => [a.x - b.x, a.y - b.y, a.z - b.z];
  return clip.frames.map((f) => {
    const pose = { landmarks: marks(f.image), worldLandmarks: marks(f.world) };
    if (!f.image[0] || D.observe(pose, null).problem) return null;
    const w = body(pose.worldLandmarks[0], pose.landmarks[0], { w: clip.w, h: clip.h });
    return { upper: bone(w[12], w[14]), fore: bone(w[14], w[16]) };
  });
}

function before() {
  const steady = D.createFilter(), map = D.createMapper(D.CONFIG);
  return { sim: KIT, home: D.HOME, links: (q) => ({ upper: link(q.base, q.shoulder - 90), fore: link(q.base, q.elbow - 90), base: q.base }),
    pose(pose, hand, size, t) {
      const seen = D.observe(pose, hand), point = seen.point && steady(seen.point, t);
      return point && { ...map(D.toRobot(point, D.DEFAULT_PROFILE)), gripper: 45 };
    } };
}
function after() {
  const arm = M.createArm(config), copy = M.createCopier(arm), sim = KIT.createSim(arm);
  return { sim, home: arm.HOME, links: (q) => { const l = arm.lean(q); return { upper: link(l.base, l.upper), fore: link(l.base, l.fore), base: l.base }; },
    pose(pose, hand, size, t) {
      if (D.observe(pose, hand).problem) return null;
      const got = copy(pose, hand, size, t);
      return got && { ...got.angles, gripper: 45 };
    } };
}

const arm = M.createArm(config);
function limit(real) {
  const want = M.wishFrom(unit(real.upper), unit(real.fore)), q = arm.follow({ ...want, hand: 0, roll: 0 });
  if (!q) return { frozen: true, upper: NaN, fore: NaN }; // the page would hold the last pose
  const l = arm.lean(q);
  return { reachable: Math.abs(l.upper - want.upper) < SAME_DEG && Math.abs(l.fore - want.fore) < SAME_DEG && Math.abs(l.base - want.heading) < SAME_DEG,
    upper: angle(link(l.base, l.upper), real.upper), fore: angle(link(l.base, l.fore), real.fore) };
}

function run(clip, control) {
  const size = { w: clip.w, h: clip.h }, desk = control.sim.createDesk(1), out = [];
  desk.world.cubes = desk.world.bins = []; // an empty desk: only the arm counts here
  let command = null, simulated = 0;
  for (const f of clip.frames) {
    const pose = { landmarks: marks(f.image), worldLandmarks: marks(f.world) }, hand = { landmarks: marks(f.hands), worldLandmarks: marks(f.handsWorld) };
    command = control.pose(pose, hand, size, f.t) ?? command;
    for (; simulated < f.t; simulated += control.sim.STEP_S) control.sim.step(desk, command ?? control.home);
    out.push(command && { commanded: control.links(command), moving: control.links(desk.q) });
  }
  return out;
}

function stillWindows(clip) {
  const spots = clip.frames.map((f) => f.image[0] && [14, 16].flatMap((i) => [(f.image[0][i][0] * clip.w) / clip.h, f.image[0][i][1]])), out = [];
  for (let i = 0; i + WINDOW <= spots.length; i += WINDOW / 2) {
    const w = spots.slice(i, i + WINDOW);
    // ends compared as averages, so that the tracker's own shaking does not count as movement
    if (w.every(Boolean) && w[0].every((_, k) => { const thirds = [0, 10, 20].map((a) => mean(w.slice(a, a + 10).map((p) => p[k]))); return Math.max(...thirds) - Math.min(...thirds) < STILL; })) out.push(i);
  }
  return out;
}
function shake(values) { // RMS around the best straight line
  const n = values.length, mx = (n - 1) / 2, my = mean(values), k = values.reduce((s, v, i) => s + (i - mx) * (v - my), 0) / values.reduce((s, _, i) => s + (i - mx) ** 2, 0);
  return Math.sqrt(mean(values.map((v, i) => (v - my - k * (i - mx)) ** 2)));
}
function lag(clip, real, got) {
  const pairs = real.map((r, i) => (r && got[i] ? [Math.atan2(r.upper[0] + r.fore[0], Math.max(0, r.upper[2] + r.fore[2])) / RAD, clip.frames[i].t] : null));
  const turn = (t) => { const i = clip.frames.findIndex((f) => f.t >= t); return i > 0 && got[i] && got[i - 1] ? got[i - 1] + ((got[i] - got[i - 1]) * (t - clip.frames[i - 1].t)) / (clip.frames[i].t - clip.frames[i - 1].t) : null; };
  let best = [-Infinity, NaN];
  for (let ms = 0; ms <= 1500; ms += 20) {
    const both = pairs.filter(Boolean).map(([v, t]) => [v, turn(t + ms / 1000)]).filter((p) => p[1] !== null), ma = mean(both.map((p) => p[0])), mb = mean(both.map((p) => p[1]));
    const s = both.reduce((c, [a, b]) => [c[0] + (a - ma) * (b - mb), c[1] + (a - ma) ** 2, c[2] + (b - mb) ** 2], [0, 0, 0]), r = s[0] / Math.sqrt(s[1] * s[2]);
    if (r > best[0]) best = [r, ms];
  }
  return best[0] > 0.6 ? best[1] : NaN; // otherwise the two do not follow each other well enough to say
}

function score(name) {
  const clip = JSON.parse(fs.readFileSync(path.join(dir, name)));
  const lidar = clip.frames.some((f) => f.truth), real = lidar ? clip.frames.map((f) => truth(f.truth ?? undefined)) : tracked(clip), limits = real.map((r) => r && limit(r)), still = stillWindows(clip), row = { lidar, still: still.length };
  const runs = { before: run(clip, before()), after: run(clip, after()) };
  const used = real.map((r, i) => i).filter((i) => real[i] && runs.before[i] && runs.after[i]); // the same frames for both
  row.used = used.length;
  row.frozen = used.filter((i) => limits[i].frozen).length;
  row.reachable = used.filter((i) => limits[i].reachable);
  row.limit = Object.fromEntries(['upper', 'fore'].map((k) => [k, used.map((i) => limits[i][k]).filter(Number.isFinite)]));
  for (const [which, got] of Object.entries(runs)) {
    const lift = (v) => Math.asin(unit(v)[1]) / RAD, rise = (kind, k) => used.map((i) => Math.abs(lift(got[i][kind][k]) - lift(real[i][k])));
    const error = (kind, k, list) => list.map((i) => angle(got[i][kind][k], real[i][k]));
    row[which] = Object.fromEntries(['commanded', 'moving'].map((kind) => [kind, {
      upper: error(kind, 'upper', used), fore: error(kind, 'fore', used), upperRise: rise(kind, 'upper'), foreRise: rise(kind, 'fore'), upperReach: error(kind, 'upper', row.reachable), foreReach: error(kind, 'fore', row.reachable),
      jitter: still.filter((i) => got.slice(i, i + WINDOW).every(Boolean)).map((i) => Math.max(shake(got.slice(i, i + WINDOW).map((g) => g[kind].base)),
        ...['upper', 'fore'].map((k) => shake(got.slice(i, i + WINDOW).map((g) => lift(g[kind][k])))))),
      lag: used.length > 60 ? [lag(clip, real, got.map((g) => g && g[kind].base))] : [],
    }]));
  }
  return row;
}

const names = fs.readdirSync(dir).filter((f) => f.endsWith('.json')).sort();
const scores = Object.fromEntries(names.map((n) => [n.slice(0, -5), score(n)]));
const say = (a) => (a.length ? `${at(a, 0.5).toFixed(0)} / ${at(a, 0.9).toFixed(0)}` : '-');
const table = (list) => Object.fromEntries(['before', 'after'].flatMap((which) => ['commanded', 'moving'].map((kind) => {
  const all = (k) => list.flatMap((r) => r[which][kind][k]), lags = all('lag').filter(Number.isFinite), jitter = all('jitter');
  return [`${which}, ${kind}`, { 'upper arm °': say(all('upper')), 'forearm °': say(all('fore')), 'upper (up/down only)': say(all('upperRise')), 'forearm (up/down only)': say(all('foreRise')), 'upper, could be copied': say(all('upperReach')), 'forearm, could be copied': say(all('foreReach')),
    'jitter °': jitter.length ? at(jitter, 0.5).toFixed(2) : '-', 'lag ms': lags.length ? `${at(lags, 0.5)} (${lags.length} clips)` : '-' }];
})));
const all = Object.keys(scores), scored = all.filter((n) => scores[n].used && scores[n].lidar);
const GROUPS = { TUNED: scored.filter((n) => !HELD_OUT.includes(n)), 'HELD OUT': scored.filter((n) => HELD_OUT.includes(n)),
  "NO LIDAR, against the tracker's own arm (not independent)": all.filter((n) => scores[n].used && !scores[n].lidar) };
if (args.includes('--clips')) for (const n of all) GROUPS[`  ${n}`] = [n];
console.log('median / 90th percentile');
for (const [title, list] of Object.entries(GROUPS)) {
  if (!list.length) continue;
  const rows = list.map((n) => scores[n]), sum = (f) => rows.reduce((s, r) => s + f(r), 0);
  console.log(`\n${title}: ${list.join(', ')}\n${sum((r) => r.used)} frames, ${sum((r) => r.reachable.length)} could be copied, ${sum((r) => r.frozen)} without any answer, ${sum((r) => r.still)} still windows; arm's own limit: upper ${say(rows.flatMap((r) => r.limit.upper))}, forearm ${say(rows.flatMap((r) => r.limit.fore))}`);
  console.table(table(rows));
}
