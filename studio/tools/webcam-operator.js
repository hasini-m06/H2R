// Measures how easy the Human arm view is to use, with a simulated webcam operator (no camera, deterministic).
//   node tools/webcam-operator.js [table|mimic] [seeds] [normal|rough|real] [watch]
// watch: the operator also reads the marker and, REACT s after it lands on a cube they do not want, steers away from it.
// The operator sees the scene late, aims a few cm off, shakes, and is tracked at 20 fps with dropouts. Everything
// after the landmarks is the page's own code path: teleop.js -> teleop policy -> runner -> physics.
const path = require('path');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'teleop']) require(path.join(__dirname, '../web/core', f + '.js'));
const { teleop: TP, robot: R, world: W, runner: RN } = globalThis.CR;

const LEVELS = {
  normal: { shake: 0.005, depthShake: 0.02, aim: 0.025, lag: 0.15, drop: 0.01 },
  rough: { shake: 0.01, depthShake: 0.035, aim: 0.04, lag: 0.2, drop: 0.03 }, // fraction of the picture, m, m, s, chance per tracked frame
  // depth from one camera is not just shaky but off by a slowly wandering amount (~10 cm, measured on real clips against LiDAR)
  real: { shake: 0.01, depthShake: 0.035, aim: 0.04, lag: 0.2, drop: 0.03, depthOff: 0.1 },
};
const REACT = 0.35, FPS = 20, SPEED = 0.35, PATIENCE = 3, MAX_TIME = 90; // tracked frames/s, hand speed m/s, s before re-aiming, s
const SIZE = { w: 640, h: 480 };

function bodyView() {
  const image = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.99 }));
  image[11] = { x: 0.62, y: 0.85, visibility: 0.99 };
  image[12] = { x: 0.38, y: 0.85, visibility: 0.99 };
  return image;
}
// Where the hand must be in the picture to point at table spot p (inverse of tableTarget).
function handFor(image, p) {
  const M = TP.TABLE_MAP, sw = (image[11].x - image[12].x) * SIZE.w;
  return { x: 0.5 + ((p.x / M.x) * sw) / SIZE.w, y: 0.85 - (((p.z - M.z0) / M.z) * sw) / SIZE.h };
}
const handAt = (x, y) => Array.from({ length: 21 }, () => ({ x, y }));

function runOperator(seed, mode, level = 'normal', watch = false) {
  const L = LEVELS[level], r = W.rng(seed * 7 + 13), dt = 1 / W.SIM_HZ, every = Math.round(W.SIM_HZ / FPS);
  const policy = TP.createTeleopPolicy(), ep = RN.createEpisode(seed, { policy, maxTime: MAX_TIME });
  const image = bodyView(), pilot = TP.createPilot();
  const wish = ep.world.cubes.map((c) => c.color).sort(() => r.next() - 0.5);
  const count = { wrong: 0 };
  let marked = null, markedAt = 0;
  let off = null;
  let pos = { x: 0, y: 0.9, z: 0.25 }, want = null, bias = null, since = 0, lostUntil = 0, shake = [0, 0, 0], seen = [], wasHeld = null;
  for (let i = 0; !ep.done; i++) {
    const t = ep.world.t, held = ep.world.cubes.find((c) => R.ARMS.includes(c.heldBy));
    if (held && held.color !== wasHeld && want && want !== held.color) count.wrong++;
    // the operator looks at the scene, picks what to do next, and re-aims when nothing has happened for a while
    const next = held ? 'bin ' + held.color : wish.find((c) => !W.cubeInBin(ep.world, ep.world.cubes.find((k) => k.color === c))) || null;
    if (next !== want || t - since > PATIENCE) {
      [want, since] = [next, t];
      bias = { x: r.gauss() * L.aim, y: r.gauss() * L.aim, z: r.gauss() * L.aim };
    }
    wasHeld = held ? held.color : null;
    const goal = held ? W.binFor(ep.world, held.color) : want ? ep.world.cubes.find((c) => c.color === want).pos : { x: 0, z: 0.25 };
    const g = { x: goal.x + bias.x, y: (held ? 0.92 : 0.81) + bias.y, z: goal.z + bias.z };
    const d = Math.hypot(g.x - pos.x, g.y - pos.y, g.z - pos.z), k = Math.min(1, (SPEED * dt) / Math.max(d, 1e-9));
    pos = { x: pos.x + (g.x - pos.x) * k, y: pos.y + (g.y - pos.y) * k, z: pos.z + (g.z - pos.z) * k };
    seen.push(pos);
    if (i % every === 0) {
      if (t > lostUntil && r.next() < L.drop) lostUntil = t + r.range(0.2, 0.7);
      const late = seen[Math.max(0, seen.length - 1 - Math.round(L.lag / dt))];
      if (L.depthOff) off = 0.985 * (off ?? r.gauss() * L.depthOff) + 0.17 * r.gauss() * L.depthOff; // wanders over a few seconds
      shake = shake.map((v) => 0.5 * v + Math.sqrt(0.75) * r.gauss());
      let raw = null;
      if (t >= lostUntil && mode === 'table') {
        const h = handFor(image, late);
        raw = TP.tableTarget(image, handAt(h.x + shake[0] * L.shake, h.y + shake[1] * L.shake), SIZE);
      } else if (t >= lostUntil) { // mimic: the arm mapping's output with its noise; depth is the worst axis
        raw = TP.clampTarget('right', { x: late.x + shake[0] * L.shake * 1.5, y: late.y + shake[1] * L.shake * 1.5, z: late.z + shake[2] * L.depthShake + (off || 0) });
      }
      pilot.track(mode, 'right', raw, t);
    }
    const shown = pilot.command(ep, policy, { mode, assist: true }).right, wrongMark = !held && want && shown.cube && shown.cube !== want ? shown.cube : null;
    if (wrongMark !== marked) [marked, markedAt] = [wrongMark, t];
    if (watch && marked && t - markedAt > REACT) { // aim 4 cm past the wanted cube, on the side away from the marked one
      const a = ep.world.cubes.find((c) => c.color === want).pos, b = ep.world.cubes.find((c) => c.color === marked).pos, gap = Math.hypot(a.x - b.x, a.z - b.z);
      bias = { x: bias.x / 2 + (0.04 * (a.x - b.x)) / gap, y: bias.y, z: bias.z / 2 + (0.04 * (a.z - b.z)) / gap };
      [markedAt, since] = [t, t];
    }
    ep.queue = [];
    RN.stepEpisode(ep);
  }
  const n = (type) => ep.events.filter((e) => e.type === type).length;
  const sorted = ep.world.cubes.filter((c) => W.cubeInBin(ep.world, c)).length;
  return { seed, sorted, done: ep.success, time: ep.world.t, miss: n('miss'), slip: n('slip'), drop: n('drop'), wrong: count.wrong, fell: ep.failure === 'cube fell off table', events: ep.events };
}

function measure(mode, seeds, level, watch) {
  const runs = Array.from({ length: seeds }, (_, i) => runOperator(7001 + i, mode, level, watch));
  const sum = (f) => runs.reduce((a, x) => a + f(x), 0), sorted = sum((x) => x.sorted);
  return { mode, level: level + (watch ? ' watch' : ''), 'all 3 sorted': `${sum((x) => +x.done)}/${seeds}`, cubes: `${sorted}/${seeds * 3}`, 's per cube': +(sum((x) => x.time) / Math.max(1, sorted)).toFixed(1), misses: sum((x) => x.miss), slips: sum((x) => x.slip), drops: sum((x) => x.drop), 'wrong picks': sum((x) => x.wrong), 'off table': sum((x) => +x.fell), failed: runs.filter((x) => !x.done).map((x) => x.seed).join(' ') };
}

if (require.main === module) {
  const [mode, seeds = 40, level, watch] = process.argv.slice(2);
  console.table((mode ? [mode] : ['table', 'mimic']).flatMap((m) => (level ? [level] : ['normal', 'rough']).map((l) => measure(m, +seeds, l, watch === 'watch'))));
}
module.exports = { runOperator, measure };
