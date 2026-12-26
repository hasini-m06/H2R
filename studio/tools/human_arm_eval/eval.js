// How far is the drawn G1 arm from the person's arm? Real clips -> cached trackers (track.js) -> the page's own code -> truth.
//   node tools/human_arm_eval/eval.js DATA_DIR [on|off] [crop]     # grab assist on or off (default off), cropped pictures
// Truth: the phone's LiDAR at the tracker's joint pixels (so errors of the tracker in the picture itself do not show), moved from
// the skin to the joint, in a frame made of gravity (phone) and the person's shoulder line. The hand's truth is the LiDAR at its knuckles, noisier still. A frame counts only when both bones
// have a plausible length and the direction does not jump; that choice uses nothing of the code under test.
// Time is replayed: each result reaches the page after the tracker's own run time and the simulation runs at 60 Hz in between.
// The webcam's own delay (some 30-80 ms) is not in the lag.
const fs = require('fs'), path = require('path'), { execFile } = require('child_process');
for (const f of ['physics', 'physics-grasp', 'world', 'robot', 'fake-groot', 'runner', 'teleop']) require(`../../web/core/${f}.js`);
require('../../web/assets/g1/g1-model.js');
require('../../web/core/g1.js');
const { teleop: TP, runner: RN, robot: R, world: W, g1: G } = globalThis.CR;

// One man in every clip but Front_File_002. "tuned" may be used to choose constants, the rest only to check them.
const GROUPS = {
  tuned: ['Front_File_000', 'Front_File_001', 'Front_File_004', 'Front_File_006', 'Front_File_007'],
  'held out, same man': ['Front_File_003', 'Front_File_005'],
  'held out, a woman': ['Front_File_002'],
  'held out, from the side': ['Side_File_000'],
};
const NO_TRUTH = ['nsl-my-dear-friend', 'nsl-tomorrow-tuesday', 'nsl-yes-i-am-a-woman', 'sign-alphabet-ghana']; // jitter only
const BONES = { default: { upper: 0.255, fore: 0.245 }, Front_File_002: { upper: 0.295, fore: 0.297 } }; // m, medians of the LiDAR
const MAX_OFF = 0.2, SHOULDERS = [0.28, 0.4], MAX_JUMP = 25; // share of the bone length; m; degrees from the median of the neighbours
const SKIN = { 11: 0.05, 12: 0.05, 13: 0.035, 14: 0.035, 15: 0.02, 16: 0.02 }; // m from the seen skin to the joint
const HAND = { long: [0.07, 0.115], wide: [0.045, 0.09] }; // m, wrist to middle knuckle, index to pinky knuckle
const MS = { pose: 23, hand: 30 }; // tracker run time per frame on this computer's CPU, one clip at a time

const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = (a) => Math.hypot(...a);
const unit = (a) => { const n = len(a) || 1; return a.map((v) => v / n); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const deg = (a, b) => (Math.acos(Math.max(-1, Math.min(1, dot(unit(a), unit(b))))) * 180) / Math.PI;
const pct = (a, p) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[Math.floor((s.length - 1) * p)] : NaN; };
const xyz = (v) => [v.x, v.y, v.z];
const within = (v, [lo, hi]) => v > lo && v < hi;
const median3 = (list) => [0, 1, 2].map((k) => pct(list.map((v) => v[k]), 0.5));

function load(dir, name, crop) {
  const json = (f) => JSON.parse(fs.readFileSync(path.join(dir, f)));
  const c = json(`${name}.json`), full = json(`${name}.tracks.json`);
  return { ...c, name, full, tracks: crop ? json(`${name}.crop.tracks.json`) : full };
}

// Per frame { left: {upper, fore} | null, right } in the robot's frame (x = its left, y up, z forward).
function truthOf(dir, c) {
  const raw = fs.readFileSync(path.join(dir, `${c.name}.depth`)), depth = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const L = BONES[c.name] || BONES.default, [f, cx, cy] = c.K;
  const joint = (k, i) => c.full.frames[k].image && point(k, c.full.frames[k].image[i], 2, 0.25, SKIN[i]);
  const point = (k, p, around, share, skin) => {
    const u = p && Math.round(p.x * c.w), v = p && Math.round(p.y * c.h);
    if (!p || u < 3 || v < 3 || u > c.w - 4 || v > c.h - 4) return null;
    const near = [];
    for (let y = -around; y <= around; y++) for (let x = -around; x <= around; x++) near.push(depth[k * c.w * c.h + (v + y) * c.w + u + x]);
    const z = pct(near, share) + skin;
    return [((p.x * c.w - cx) / f) * z, ((p.y * c.h - cy) / f) * z, z];
  };
  const fits = (v, want) => Math.abs(len(v) - want) < MAX_OFF * want;
  const all = c.t.map((_, k) => {
    const [sl, sr] = [joint(k, 11), joint(k, 12)], out = { left: null, right: null };
    if (!sl || !sr || len(sub(sl, sr)) < SHOULDERS[0] || len(sub(sl, sr)) > SHOULDERS[1]) return out;
    const up = unit(c.up[k]), line = sub(sl, sr), x = unit(sub(line, up.map((v) => v * dot(line, up)))), z = cross(x, up);
    for (const side of R.ARMS) {
      const j = TP.POSE[side], [s, e, w] = [joint(k, j.shoulder), joint(k, j.elbow), joint(k, j.wrist)];
      if (!s || !e || !w || !fits(sub(e, s), L.upper) || !fits(sub(w, e), L.fore)) continue;
      const turn = (v) => unit([dot(v, x), dot(v, up), dot(v, z)]);
      out[side] = { upper: turn(sub(e, s)), fore: turn(sub(w, e)), hand: null };
      // the back of the hand: wrist, index, middle and pinky knuckles, when their distances are those of a hand
      const { image, hands, handWorlds } = c.full.frames[k], lm = TP.assignHands(image, hands)[side];
      const pose = ([h0, h5, h9, h17]) => ({ finger: turn(sub(h9, h0)), palm: turn(cross(sub(h5, h0), sub(h17, h0)).map((v) => (side === 'left' ? -v : v))) });
      if (!lm) continue;
      out[side].tracked = pose([0, 5, 9, 17].map((i) => xyz(handWorlds[hands.indexOf(lm)][i])));
      const h = [0, 5, 9, 17].map((i) => point(k, lm[i], 1, 0.5, 0));
      if (h.every(Boolean) && within(len(sub(h[2], h[0])), HAND.long) && within(len(sub(h[1], h[3])), HAND.wide)) out[side].hand = pose(h);
    }
    return out;
  });
  return all.map((a, k) => Object.fromEntries(R.ARMS.map((side) => {
    const near = all.slice(Math.max(0, k - 3), k + 4).map((b) => b[side]).filter(Boolean);
    if (!a[side] || near.length < 4) return [side, null];
    const mid = { upper: median3(near.map((b) => b.upper)), fore: median3(near.map((b) => b.fore)) };
    if (!['upper', 'fore'].every((b) => deg(a[side][b], mid[b]) < MAX_JUMP)) return [side, null];
    const hands = near.map((b) => b.hand).filter(Boolean);
    const steady = a[side].hand && hands.length >= 4 && ['finger', 'palm'].every((b) => deg(a[side].hand[b], median3(hands.map((v) => v[b]))) < MAX_JUMP);
    return [side, { ...a[side], hand: steady ? a[side].hand : null }];
  })));
}

// Clips without LiDAR: only the hand tracker's own directions, in the frame of a level camera and the tracked shoulders.
function handsOnly(c) {
  return c.full.frames.map(({ image, world, hands, handWorlds }) => {
    const out = { left: null, right: null };
    if (!world) return out;
    const up = [0, -1, 0], line = sub(xyz(world[11]), xyz(world[12])), x = unit([line[0], 0, line[2]]), z = cross(x, up), by = TP.assignHands(image, hands);
    const turn = (v) => unit([dot(v, x), dot(v, up), dot(v, z)]);
    for (const side of R.ARMS) if (by[side] && TP.armVisible(image, side)) {
      const [a, b, m, d] = [0, 5, 9, 17].map((i) => xyz(handWorlds[hands.indexOf(by[side])][i]));
      out[side] = { tracked: { finger: turn(sub(m, a)), palm: turn(cross(sub(b, a), sub(d, a)).map((v) => (side === 'left' ? -v : v))) } };
    }
    return out;
  });
}

// Same steps as ui/human-arm.js (trackFrame, drive, commandArms) and viewer.js (syncG1), without the page.
function replay(c, assist) {
  const size = { w: c.tracks.w, h: c.tracks.h }, mimic = TP.createMimic(), arms = G.createArms(), dt = 1 / W.SIM_HZ;
  let seed = 7001, ep, pilot, policy, at = 0, busyUntil = 0, result = null, next = 0, hints = null, hands = null, count = 0;
  const fresh = () => { policy = TP.createTeleopPolicy(); ep = RN.createEpisode(seed++, { policy, maxTime: 1e6 }); pilot = TP.createPilot(); };
  fresh();
  const shown = [], stages = [], source = [];
  function drive({ f, k, looked }) {
    if (looked) hands = { landmarks: f.hands, worldLandmarks: f.handWorlds };
    const out = mimic.track(f.world, f.image, hands, size, c.t[k]);
    if (!f.image) return;
    [stages[k], source[k], hints] = [{}, {}, {}];
    for (const side of R.ARMS) {
      pilot.track('mimic', side, out[side].target, ep.world.t);
      hints[side] = out[side].hint;
      source[k][side] = out[side].source || 'none';
      if (out[side].hint) stages[k][side] = { tracker: TP.armHint(f.world, side), corrected: TP.armHint(mimic.world, side), smoothed: out[side].hint };
    }
  }
  for (let time = 0; time < c.t[c.n - 1]; time += dt) {
    if (result && time >= busyUntil) { drive(result); result = null; }
    while (at + 1 < c.n && c.t[at + 1] <= time) at++;
    if (!result && at >= next) { // the worker takes the newest picture as soon as it is free, and looks at the hands every second time
      result = { f: c.tracks.frames[at], k: at, looked: count++ % 2 === 0 };
      next = at + 1;
      busyUntil = time + (MS.pose + (result.looked ? MS.hand : 0)) / 1000;
    }
    if (ep.done) fresh();
    const doing = pilot.command(ep, policy, { mode: 'mimic', assist });
    ep.queue = [];
    const from = ep.world;
    RN.stepEpisode(ep);
    const q = arms.step(Object.fromEntries(R.ARMS.map((a) => [a, R.fk(a, ep.robot.q[a]).ee])), hints && TP.freeHands(hints, doing), from === replay.world ? dt : -1);
    replay.world = from;
    const T = G.fk({ ...G.stanceQ(), ...q.left, ...q.right }), p = (link) => [T[link][3], T[link][7], T[link][11]];
    shown.push(Object.fromEntries(R.ARMS.map((s) => {
      const [a, e, w] = ['shoulder_roll', 'elbow', 'wrist_yaw'].map((l) => p(`${s}_${l}_link`)), h = T[`${s === 'left' ? 'L' : 'R'}_hand_base_link`];
      return [s, { upper: unit(sub(e, a)), fore: unit(sub(w, e)), finger: [-h[1], -h[5], -h[9]], palm: [-h[0], -h[4], -h[8]] }];
    })));
  }
  return { stages, source, at: (t) => shown[Math.max(0, Math.min(shown.length - 1, Math.round(t / dt)))] };
}

// Delay (ms) between the forearm in the picture and the drawn forearm seen from the front, over both arms. NaN when little moved.
function lagOf(c, run) {
  const seen = (k, side) => {
    const im = c.full.frames[k].image, j = TP.POSE[side], width = im && Math.hypot(im[11].x - im[12].x, ((im[11].y - im[12].y) * c.h) / c.w);
    return im && TP.armVisible(im, side) && c.t[k] > 1 && c.t[k] + 0.8 < c.t[c.n - 1] ? [(im[j.wrist].x - im[j.elbow].x) / width, ((im[j.elbow].y - im[j.wrist].y) * c.h) / c.w / width] : null;
  };
  let best = [-Infinity, NaN];
  for (let ms = 0; ms <= 800; ms += 10) {
    let ab = 0, aa = 0, bb = 0;
    for (const side of R.ARMS) {
      const pairs = c.t.map((t, k) => [seen(k, side), run.at(t + ms / 1000)[side].fore]).filter((p) => p[0]);
      const mean = [0, 1].map((i) => [0, 1].map((d) => pairs.reduce((s, p) => s + p[i][d], 0) / pairs.length));
      for (const p of pairs) for (const d of [0, 1]) { const a = p[0][d] - mean[0][d], b = p[1][d] - mean[1][d]; ab += a * b; aa += a * a; bb += b * b; }
    }
    const r = ab / Math.sqrt(aa * bb);
    if (r > best[0]) best = [r, ms];
  }
  return best[0] > 0.5 ? best[1] : NaN;
}

// Shake (degrees, RMS around the window's mean) of the drawn forearm while the wrist and elbow hardly move in the picture for 0.7 s.
function jitterOf(c, run) {
  const out = [], half = 10;
  for (let k = half; k + half < c.n; k += half) for (const side of R.ARMS) {
    const j = TP.POSE[side], win = c.full.frames.slice(k - half, k + half + 1);
    if (!win.every((f) => f.image && TP.armVisible(f.image, side))) continue;
    const width = Math.abs(win[0].image[11].x - win[0].image[12].x), still = [j.elbow, j.wrist].every((i) => ['x', 'y'].every((a) => {
      const v = win.map((f) => f.image[i][a] * (a === 'y' ? c.h / c.w : 1));
      return Math.max(...v) - Math.min(...v) < 0.1 * width; // about 3 cm
    }));
    if (!still) continue;
    const dirs = win.map((_, i) => run.at(c.t[k - half + i] + 0.2)[side].fore), mean = unit(dirs.reduce((s, d) => s.map((v, i) => v + d[i])));
    out.push(Math.sqrt(dirs.reduce((s, d) => s + deg(d, mean) ** 2, 0) / dirs.length));
  }
  return out;
}

function measure(dir, name, assist, crop) {
  const c = load(dir, name, crop), run = replay(c, assist), out = { name, jitter: jitterOf(c, run), lag: lagOf(c, run), kept: 0, err: {}, flips: 0 };
  let last = {};
  for (const s of run.source) if (s) { for (const side of R.ARMS) out.flips += last[side] && last[side] !== s[side] ? 1 : 0; last = s; }
  const n = run.source.filter(Boolean).length;
  out.source = Object.fromEntries(['arm', 'hand', 'none'].map((k) => [k, run.source.filter(Boolean).flatMap((s) => R.ARMS.map((a) => s[a])).filter((v) => v === k).length / (2 * n)]));
  const truth = c.up ? truthOf(dir, c) : handsOnly(c), add = (stage, bone, v) => ((out.err[stage] = out.err[stage] || { upper: [], fore: [] })[bone].push(v));
  if (c.up) out.kept = truth.reduce((s, a) => s + !!a.left + !!a.right, 0) / (2 * c.n);
  out.hand = { finger: [], palm: [] };
  out.tracked = { finger: [], palm: [] };
  truth.forEach((a, k) => {
    for (const side of R.ARMS) for (const of of ['hand', 'tracked']) if (a[side] && a[side][of] && c.t[k] >= 1) for (const b of ['finger', 'palm']) out[of][b].push(deg(run.at(c.t[k])[side][b], a[side][of][b]));
    for (const side of R.ARMS) for (const bone of ['upper', 'fore']) {
      if (!a[side] || !a[side].upper || c.t[k] < 1) continue; // the robot starts from rest
      const s = run.stages[k] && run.stages[k][side];
      if (s) for (const [stage, hint] of Object.entries(s)) add(stage, bone, deg(xyz(hint[bone]), a[side][bone]));
      if (crop && !s) continue; // out of the cropped picture: the robot rests
      add('drawn', bone, deg(run.at(c.t[k])[side][bone], a[side][bone]));
    }
  });
  return out;
}

const [dir, assist = 'off', crop, only] = process.argv.slice(2);
if (only) {
  process.stdout.write(JSON.stringify(measure(dir, only, assist === 'on', crop === 'crop')));
} else if (dir) {
  const here = (name) => fs.existsSync(path.join(dir, `${name}${crop === 'crop' ? '.crop' : ''}.tracks.json`));
  const one = (name) => new Promise((done, fail) => execFile(process.execPath, [__filename, dir, assist, crop || 'full', name], { maxBuffer: 1e9 }, (err, text) => (err ? fail(err) : done(JSON.parse(text)))));
  const two = (a) => (a && a.length ? `${pct(a, 0.5).toFixed(0)}/${pct(a, 0.9).toFixed(0)}` : '-').padStart(7);
  const stages = ['tracker', 'corrected', 'smoothed', 'drawn'];
  const row = (label, r) => console.log(`${label.padEnd(26)}${`${(100 * r.kept).toFixed(0)}%`.padStart(5)} |${stages.map((s) => `${two(r.err[s] && r.err[s].upper)}${two(r.err[s] && r.err[s].fore)} |`).join('')}${two(r.hand && r.hand.finger)}${two(r.hand && r.hand.palm)} ${String(r.hand ? r.hand.palm.length : 0).padStart(4)} |${two(r.tracked && r.tracked.finger)}${two(r.tracked && r.tracked.palm)} |${String(r.lag).padStart(5)} ${pct(r.jitter, 0.5).toFixed(1).padStart(6)}  ${Object.entries(r.source || {}).map(([k, v]) => `${k} ${(100 * v).toFixed(0)}%`).join(' ')}, ${r.flips} changes`);
  const pool = (list) => ({ kept: list.reduce((s, r) => s + r.kept, 0) / list.length, lag: pct(list.map((r) => r.lag), 0.5), jitter: list.flatMap((r) => r.jitter), flips: list.reduce((s, r) => s + r.flips, 0), ...Object.fromEntries(['hand', 'tracked'].map((of) => [of, { finger: list.flatMap((r) => (r[of] ? r[of].finger : [])), palm: list.flatMap((r) => (r[of] ? r[of].palm : [])) }])),
    err: Object.fromEntries(stages.map((s) => [s, Object.fromEntries(['upper', 'fore'].map((b) => [b, list.flatMap((r) => (r.err[s] ? r.err[s][b] : []))]))])) });
  (async () => {
    console.log(`grab assist ${assist}${crop === 'crop' ? ', cropped' : ''}. Degrees off the truth, median/90th percentile, upper arm then forearm; drawn hand, fingers then palm, against the LiDAR (n frames) and against the hand tracker; lag ms; shake while still, degrees`);
    console.log(`${'clip'.padEnd(26)} kept |${stages.map((s) => s.padStart(14) + ' |').join('')}  hand (LiDAR)  n | hand (tracker) |  lag  shake  followed by`);
    const names = [...Object.values(GROUPS).flat(), ...NO_TRUTH].filter(here), all = Object.fromEntries((await Promise.all(names.map(one))).map((r) => [r.name, r]));
    names.forEach((n) => row(n, all[n]));
    for (const [g, list] of Object.entries({ ...GROUPS, 'no truth (hands only)': NO_TRUTH })) if (list.some(here)) row(`= ${g}`, pool(list.filter(here).map((n) => all[n])));
  })();
} else throw new Error('usage: eval.js DATA_DIR [on|off] [crop]');
