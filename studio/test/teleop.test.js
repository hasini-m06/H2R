'use strict';
const test = require('node:test');
const assert = require('node:assert');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'teleop']) require(`../web/core/${f}.js`);
const { teleop: TP, robot: R, world: W, runner: RN } = globalThis.CR;

// A person facing the camera: their left shoulder appears at image right (+x), arms bent in front.
function pose(over = {}) {
  const w = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  Object.assign(w, {
    11: { x: 0.18, y: -0.45, z: 0 }, 13: { x: 0.22, y: -0.2, z: -0.1 }, 15: { x: 0.2, y: -0.15, z: -0.35 },
    12: { x: -0.18, y: -0.45, z: 0 }, 14: { x: -0.22, y: -0.2, z: -0.1 }, 16: { x: -0.2, y: -0.15, z: -0.35 },
  });
  for (const [k, v] of Object.entries(over)) w[k] = { ...w[k], ...v };
  return w;
}

test('teleop: the robot arm points the same way as yours, whatever pose you calibrated in', () => {
  // regression: the old relative mapping glued the calibration pose to a fixed ready pose, so the robot
  // arm pointed away from the operator's arm whenever they were not in exactly that pose
  const calib = TP.calibrate(pose({ 15: { x: 0.45, y: -0.45, z: 0 } })); // calibrated with the arm out sideways
  const w = pose(), t = TP.retargetArm(w, calib, 'left'), s = R.SHOULDER.left;
  // G1 upper arm (0.184 m from the shoulder roll centre) along yours, then the forearm along yours
  const dir = (a, b) => { const d = [b.x - a.x, a.y - b.y, a.z - b.z], n = Math.hypot(...d); return d.map((v) => v / n); };
  const u = dir(w[11], w[13]), f = dir(w[13], w[15]), elbow = [s.x + 0.041 + 0.184 * u[0], s.y - 0.003 + 0.184 * u[1], s.z + 0.184 * u[2]];
  const fore = [t.x - elbow[0], t.y - elbow[1], t.z - elbow[2]];
  const cos = (f[0] * fore[0] + f[1] * fore[1] + f[2] * fore[2]) / Math.hypot(...fore);
  assert.ok(cos > 0.99, `forearm direction cos ${cos}`);
  assert.ok(R.ik('left', t).reachable, 'target is reachable');
});

test('teleop: wrist toward the camera = robot hand forward, up = up, to the person\'s left = robot left', () => {
  const calib = TP.calibrate(pose()), base = TP.retargetArm(pose(), calib, 'left');
  const fwd = TP.retargetArm(pose({ 13: { z: -0.2 }, 15: { z: -0.45 } }), calib, 'left'); // the whole arm swings forward
  const up = TP.retargetArm(pose({ 15: { y: -0.25 } }), calib, 'left');
  const left = TP.retargetArm(pose({ 15: { x: 0.28 } }), calib, 'left');
  assert.ok(fwd.z > base.z + 0.03, 'forward');
  assert.ok(up.y > base.y + 0.05, 'up');
  assert.ok(left.x > base.x + 0.05, 'left');
});

test('teleop: targets stay reachable and never go below a cube centre over the table', () => {
  const low = TP.clampTarget('left', { x: 0.1, y: 0.5, z: 0.25 });
  assert.ok(low.y >= W.TABLE.top + W.CUBE / 2 - 0.0101, `y ${low.y}`);
  const far = TP.clampTarget('right', { x: -1, y: 0.9, z: 1 });
  const s = R.SHOULDER.right;
  assert.ok(Math.hypot(far.x - s.x, far.y - s.y, far.z - s.z) <= TP.REACH + 1e-9);
});

test('teleop: pinch grip has hysteresis and keeps state when the hand is not visible', () => {
  assert.equal(TP.gripFrom(0.2, false), true);
  assert.equal(TP.gripFrom(0.45, true), true);
  assert.equal(TP.gripFrom(0.7, true), false);
  assert.equal(TP.gripFrom(null, true), true);
});

test('teleop: an operator driving the hand picks a cube and drops it in its bin in the physics sim', () => {
  const policy = TP.createTeleopPolicy();
  const ep = RN.createEpisode(1847, { policy, maxTime: 60 });
  const cube = ep.world.cubes.find((c) => c.color === 'red'), bin = ep.world.bins.find((b) => b.color === 'red');
  const arm = R.nearestArm(cube.pos), hover = 0.88, drop = 0.85;
  const waypoints = [
    [{ x: cube.pos.x, y: hover, z: cube.pos.z }, 0], [{ ...cube.pos }, 0], [{ ...cube.pos }, 1],
    [{ x: cube.pos.x, y: hover, z: cube.pos.z }, 1], [{ x: bin.x, y: hover, z: bin.z }, 1], [{ x: bin.x, y: drop, z: bin.z }, 1],
    [{ x: bin.x, y: drop, z: bin.z }, 0], [{ x: bin.x, y: hover, z: bin.z }, 0],
  ];
  let pos = { ...policy.targets[arm].pos };
  for (const [goal, grip] of waypoints) {
    for (let i = 0; i < 90 && !ep.done; i++) { // 1.5 s per waypoint at <= 0.3 m/s, like a careful operator
      const d = Math.hypot(goal.x - pos.x, goal.y - pos.y, goal.z - pos.z), step = Math.min(1, 0.005 / Math.max(d, 1e-9));
      pos = { x: pos.x + (goal.x - pos.x) * step, y: pos.y + (goal.y - pos.y) * step, z: pos.z + (goal.z - pos.z) * step };
      policy.set(arm, pos, grip);
      ep.queue = [];
      RN.stepEpisode(ep);
    }
  }
  for (let i = 0; i < 120 && !ep.done; i++) { ep.queue = []; RN.stepEpisode(ep); }
  const types = ep.events.map((e) => `${e.type}:${e.color}`);
  assert.ok(types.includes('grasp:red'), types.join(' '));
  assert.ok(types.includes('place:red'), types.join(' '));
  assert.ok(W.cubeInBin(ep.world, cube));
});

// Close webcam: shoulders at the bottom of a 640x480 frame, hands from Hand Landmarker (normalised image coords).
function closeView() {
  const image = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.99 }));
  image[11] = { x: 0.62, y: 0.85, visibility: 0.99 }; // person's left shoulder: image right (unmirrored)
  image[12] = { x: 0.38, y: 0.85, visibility: 0.99 };
  return image;
}
// A 21-point hand whose wrist is at (x, y) with the given palm length in normalised x units.
function handAt(x, y, palm) {
  const lm = Array.from({ length: 21 }, () => ({ x, y }));
  lm[0] = { x, y }; lm[9] = { x, y: y - palm * (640 / 480) }; lm[5] = { x: x - palm * 0.4, y: y - palm * (640 / 480) }; lm[17] = { x: x + palm * 0.4, y: y - palm * (640 / 480) };
  return lm;
}
const SIZE = { w: 640, h: 480 };

test('teleop hand mode: hand up = robot hand up, hand out = robot hand out, bigger (closer) hand = forward', () => {
  const im = closeView(), calib = TP.defaultCalib();
  const base = TP.handTarget(im, handAt(0.7, 0.7, 0.06), 'left', SIZE, calib);
  const up = TP.handTarget(im, handAt(0.7, 0.4, 0.06), 'left', SIZE, calib);
  const out = TP.handTarget(im, handAt(0.85, 0.7, 0.06), 'left', SIZE, calib);
  const near = TP.handTarget(im, handAt(0.7, 0.7, 0.08), 'left', SIZE, calib);
  assert.ok(up.y > base.y + 0.05, `up ${up.y} vs ${base.y}`);
  assert.ok(out.x > base.x + 0.03, `out ${out.x} vs ${base.x}`);
  assert.ok(near.z > base.z + 0.03, `forward ${near.z} vs ${base.z}`);
});

test('teleop hand mode: hands are assigned by body side, and out-of-frame pose wrists do not count', () => {
  const im = closeView();
  const hands = TP.assignHands(im, [handAt(0.3, 0.6, 0.06), handAt(0.75, 0.6, 0.06)]);
  assert.equal(hands.left[0].x, 0.75);
  assert.equal(hands.right[0].x, 0.3);
  im[13] = { x: 0.7, y: 1.2, visibility: 0.98 }; im[15] = { x: 0.7, y: 1.4, visibility: 0.98 }; // guessed below the frame
  assert.equal(TP.armVisible(im, 'left'), false);
});

// A sloppy webcam operator: aims 4 cm off the cube and 6 cm off the bin, never pinches.
function sloppyRun(useAssist) {
  const policy = TP.createTeleopPolicy();
  const ep = RN.createEpisode(1847, { policy, maxTime: 60 });
  const cube = ep.world.cubes.find((c) => c.color === 'red'), bin = ep.world.bins.find((b) => b.color === 'red');
  const arm = R.nearestArm(cube.pos), pilot = TP.createPilot();
  const legs = [{ x: cube.pos.x + 0.04, y: 0.8, z: cube.pos.z - 0.03 }, { x: cube.pos.x + 0.04, y: 0.8, z: cube.pos.z - 0.03 }, { x: bin.x - 0.06, y: 0.82, z: bin.z + 0.02 }, { x: bin.x - 0.06, y: 0.82, z: bin.z + 0.02 }];
  let pos = { ...policy.targets[arm].pos };
  for (const goal of legs) {
    for (let i = 0; i < 150 && !ep.done; i++) {
      const d = Math.hypot(goal.x - pos.x, goal.y - pos.y, goal.z - pos.z), step = Math.min(1, 0.006 / Math.max(d, 1e-9));
      pos = { x: pos.x + (goal.x - pos.x) * step, y: pos.y + (goal.y - pos.y) * step, z: pos.z + (goal.z - pos.z) * step };
      pilot.track('mimic', arm, pos, ep.world.t);
      pilot.command(ep, policy, { mode: 'mimic', assist: useAssist });
      ep.queue = [];
      RN.stepEpisode(ep);
    }
  }
  for (let i = 0; i < 120 && !ep.done; i++) { ep.queue = []; RN.stepEpisode(ep); }
  return { ep, cube };
}

test('grab assist: a sloppy operator (4 cm off the cube, 6 cm off the bin, no pinch) still sorts the cube', () => {
  const { ep, cube } = sloppyRun(true);
  const types = ep.events.map((e) => `${e.type}:${e.color}`);
  assert.ok(types.includes('grasp:red'), types.join(' '));
  assert.ok(W.cubeInBin(ep.world, cube), types.join(' '));
});

test('grab assist off: the same sloppy operator does not get the cube', () => {
  const { ep, cube } = sloppyRun(false);
  assert.ok(!W.cubeInBin(ep.world, cube));
});

// Table control end to end: a webcam operator whose hand lands ±2% of the frame off where it should be sorts all
// three cubes using only hand position (no pinch, no depth): table mapping + arm choice + grab assist in physics.
test('table control + grab assist: a jittery operator sorts all three cubes', () => {
  const im = closeView(), size = { w: 640, h: 480 }, M = TP.TABLE_MAP;
  const sw = Math.hypot((im[11].x - im[12].x) * size.w, 0), mid = { x: (im[11].x + im[12].x) / 2 * size.w, y: im[11].y * size.h };
  // inverse of tableTarget: where to hold the hand (normalised image coords) to aim at table point p
  const handFor = (p) => ({ x: (mid.x + (p.x / M.x) * sw) / size.w, y: (mid.y - ((p.z - M.z0) / M.z) * sw) / size.h });
  const policy = TP.createTeleopPolicy(), ep = RN.createEpisode(1847, { policy, maxTime: 120 });
  let rng = 7;
  const noise = () => ((rng = (rng * 16807) % 2147483647) / 2147483647 - 0.5) * 0.04;
  const pilot = TP.createPilot();
  let h = handFor({ x: 0, z: 0.25 });
  const order = ['red', 'blue', 'yellow'];
  for (const color of order) {
    const cube = ep.world.cubes.find((c) => c.color === color), bin = ep.world.bins.find((b) => b.color === color);
    for (const goal of [() => cube.pos, () => bin]) {
      for (let i = 0; i < 400 && !ep.done && !(goal() === bin ? W.cubeInBin(ep.world, cube) : cube.heldBy); i++) {
        const g = handFor(goal());
        h = { x: h.x + Math.sign(g.x - h.x) * Math.min(Math.abs(g.x - h.x), 0.004), y: h.y + Math.sign(g.y - h.y) * Math.min(Math.abs(g.y - h.y), 0.004) };
        pilot.track('table', 'right', TP.tableTarget(im, handAt(h.x + noise(), h.y + noise(), 0.06), size), ep.world.t);
        pilot.command(ep, policy, { mode: 'table', assist: true });
        ep.queue = [];
        RN.stepEpisode(ep);
      }
    }
    for (let i = 0; i < 90 && !ep.done; i++) { ep.queue = []; RN.stepEpisode(ep); } // let it settle in the bin
  }
  const sorted = ep.world.cubes.filter((c) => W.cubeInBin(ep.world, c)).map((c) => c.color);
  assert.deepEqual(sorted.sort(), ['blue', 'red', 'yellow'], ep.events.map((e) => `${e.type}:${e.color || ''}`).join(' '));
});

test('teleop: smoothing is heavy on tracking noise and light on fast motion, at any frame rate', () => {
  for (const fps of [10, 30, 60]) {
    const run = (at) => { const f = TP.createSmoother(TP.SMOOTH.point); let v; for (let i = 0; i <= 2 * fps; i++) v = f({ x: at(i / fps, i) }, i / fps); return v.x; };
    let noisy = 0;
    run((t, i) => i % 2 * 0.01);
    const f = TP.createSmoother(TP.SMOOTH.point);
    for (let i = 0; i <= 2 * fps; i++) { const v = f({ x: (i % 2) * 0.01 }, i / fps).x; if (i > fps) noisy = Math.max(noisy, Math.abs(v - 0.005)); }
    assert.ok(noisy < 0.0045, `${fps} fps: 5 mm of noise -> ${noisy}`);
    assert.ok(2 - run((t) => t) < 0.1, `${fps} fps: a 1 m/s motion is followed less than 0.1 s late`);
  }
});

test('teleop: after a long gap the smoother starts from the new place, and a repeated time stamp changes nothing', () => {
  const f = TP.createSmoother(TP.SMOOTH.point), first = f({ x: 0 }, 0);
  assert.deepEqual(f({ x: 1 }, 0), first);
  assert.equal(f({ x: 1 }, 5).x, 1);
});

test('teleop: hand targets never sit inside the torso, and two hands are kept apart', () => {
  const t = TP.clampTarget('left', { x: 0.02, y: 0.95, z: -0.02 });
  assert.ok(t.z >= 0.1 || Math.abs(t.x) >= 0.14, JSON.stringify(t));
  const [l, r] = TP.separate({ x: 0.01, y: 0.9, z: 0.3 }, { x: -0.01, y: 0.9, z: 0.3 });
  assert.ok(Math.hypot(l.x - r.x, l.y - r.y, l.z - r.z) >= TP.HAND_GAP - 1e-9);
  assert.ok(l.x > r.x);
});

test('teleop: a hand stays with its own arm when it crosses the body midline', () => {
  const im = closeView();
  im[16] = { x: 0.7, y: 0.6, visibility: 0.99 }; im[15] = { x: 0.85, y: 0.8, visibility: 0.99 }; // right wrist now on the left half
  assert.equal(TP.assignHands(im, [handAt(0.7, 0.6, 0.06)]).right[0].x, 0.7);
  const two = TP.assignHands(im, [handAt(0.85, 0.8, 0.06), handAt(0.7, 0.6, 0.06)]);
  assert.equal(two.left[0].x, 0.85);
  assert.equal(two.right[0].x, 0.7);
});

test('teleop: each arm can cross to the other side of the table, in front of the torso', () => {
  for (const side of R.ARMS) {
    const s = side === 'left' ? 1 : -1, image = closeView(), pilot = TP.createPilot();
    const at = (x) => TP.tableTarget(image, handAt(x, 0.85, 0.06), SIZE);
    const out = at(0.5 + s * 0.48), across = at(0.5 - s * 0.48);
    assert.ok(s * out.x > 0.38 && s * across.x < -0.38, `${side} table x ${out.x} .. ${across.x}`);
    pilot.track('table', side, across, 0);
    const cmd = pilot.command(RN.createEpisode(7001), TP.createTeleopPolicy(), { mode: 'table', assist: false }); // the hand you drive with keeps its arm
    assert.equal(cmd.active, side);
    assert.deepEqual(cmd[side].target, across);
    const t = TP.clampTarget(side, { x: -s * 0.3, y: 0.95, z: -0.02 }); // straight across the chest
    assert.ok(t.z >= 0.12, `passes in front: ${JSON.stringify(t)}`);
    assert.ok(R.ik(side, t).reachable);
  }
});

// ---- the pilot, driven by the simulated webcam operator of tools/webcam-operator.js ----
const { runOperator } = require('../tools/webcam-operator.js');

test('grab assist: a shaky operator with lag and dropouts sorts everything, in both modes, without fumbling', () => {
  for (const mode of ['table', 'mimic']) for (const seed of [7003, 7025, 7033, 7054]) { // each of these used to stall or lose cubes
    const r = runOperator(seed, mode, 'rough');
    assert.equal(r.sorted, 3, `${mode} ${seed}`);
    assert.deepEqual([r.miss, r.slip, r.drop], [0, 0, 0], `${mode} ${seed}`);
  }
});

// Drive one arm at a fixed target for `s` seconds; at(t) may return null for a lost hand.
function hold(ep, policy, pilot, s, at, options) {
  for (let i = 0; i < s * W.SIM_HZ && !ep.done; i++) {
    pilot.track(options.mode, 'right', at(ep.world.t), ep.world.t);
    options.last = pilot.command(ep, policy, options);
    ep.queue = [];
    RN.stepEpisode(ep);
  }
  return options.last;
}
const started = () => { const policy = TP.createTeleopPolicy(); return { policy, ep: RN.createEpisode(7001, { policy, maxTime: 60 }), pilot: TP.createPilot() }; };

test('grab assist: a miss reopens the hand and tries again', () => {
  const { policy, ep, pilot } = started(), cube = ep.world.cubes[0];
  const target = () => ({ ...cube.pos, y: 0.8 }), o = { mode: 'mimic', assist: true };
  const tol = ep.opts.graspTol;
  ep.opts.graspTol = 0; // the fingers close on the cube but it does not take
  hold(ep, policy, pilot, 4, target, o); // one try takes about 1.6 s
  assert.ok(ep.events.filter((e) => e.type === 'miss').length > 1, 'it keeps trying');
  ep.opts.graspTol = tol;
  hold(ep, policy, pilot, 2, target, o);
  assert.equal(cube.heldBy, 'right');
});

test('grab assist: a cube the hand only passes over is left alone', () => {
  const { policy, ep, pilot } = started(), c = ep.world.cubes[0].pos;
  hold(ep, policy, pilot, 2, (t) => ({ x: c.x - 0.35 + 0.35 * t, y: 0.82, z: c.z }), { mode: 'mimic', assist: true });
  assert.ok(!ep.events.some((e) => e.type === 'grasp'));
});

test('a lost hand keeps a held cube where it is, and an empty arm goes to rest', () => {
  const { policy, ep, pilot } = started(), cube = ep.world.cubes[0], away = { x: -0.3, y: 0.95, z: 0.25 }, o = { mode: 'mimic', assist: true };
  hold(ep, policy, pilot, 4, () => (cube.heldBy ? away : { ...cube.pos, y: 0.8 }), o);
  assert.equal(cube.heldBy, 'right');
  hold(ep, policy, pilot, 5, () => null, o);
  assert.equal(cube.heldBy, 'right');
  assert.ok(Math.hypot(cube.pos.x - away.x, cube.pos.z - away.z) < 0.05);
  const idle = started();
  assert.equal(hold(idle.ep, idle.policy, idle.pilot, 3, (t) => (t < 1 ? away : null), { mode: 'mimic', assist: true }).right.stage, 'rest');
});

test('assist off, table control: a pinch over a cube picks it up, opening lets it go', () => {
  const { policy, ep, pilot } = started(), cube = ep.world.cubes[0], at = { x: cube.pos.x, y: TP.TABLE_MAP.hover, z: cube.pos.z }, o = { mode: 'table', assist: false };
  hold(ep, policy, pilot, 2, () => at, o);
  hold(ep, policy, pilot, 2, () => at, { ...o, pinched: { right: true } });
  assert.equal(cube.heldBy, 'right');
  assert.ok(cube.pos.y > 0.84, 'lifted');
  hold(ep, policy, pilot, 1, () => at, o);
  assert.equal(cube.heldBy, null);
});

// One body seen by a pinhole camera that looks down and stands to the side. `habit` = a tracker that gives every wrist the same depth.
function filmed({ pitch = 0, yaw = 0, wrist, habit = false }) {
  const size = { w: 640, h: 480 }, f = 480, at = (x, y, z) => ({ x, y, z, visibility: 0.99 }), body = Array.from({ length: 33 }, () => at(0, 0, 0));
  Object.assign(body, { 11: at(0.17, -0.5, 0), 12: at(-0.17, -0.5, 0), 23: at(0.1, 0, 0), 24: at(-0.1, 0, 0), 13: at(0.2, -0.25, 0), 14: at(-0.2, -0.25, 0), 15: at(...wrist), 16: at(-wrist[0], wrist[1], wrist[2]) });
  const world = body.map((p) => {
    const x = p.x * Math.cos(yaw) + p.z * Math.sin(yaw), z = -p.x * Math.sin(yaw) + p.z * Math.cos(yaw);
    return { ...p, x, y: p.y * Math.cos(pitch) - z * Math.sin(pitch), z: p.y * Math.sin(pitch) + z * Math.cos(pitch) };
  });
  const image = world.map((p) => ({ x: 0.5 + (f * p.x) / (p.z + 1.6) / size.w, y: 0.5 + (f * (p.y + 0.2)) / (p.z + 1.6) / size.h, visibility: 0.99 }));
  const seen = world.map((p) => ({ ...p }));
  if (habit) for (const [e, w] of [[13, 15], [14, 16]]) { // right length and right direction in the picture, but always 6 cm nearer than the elbow
    const d = ['x', 'y', 'z'].map((k) => world[w][k] - world[e][k]), k = Math.sqrt(Math.hypot(...d) ** 2 - 0.06 ** 2) / Math.hypot(d[0], d[1]);
    Object.assign(seen[w], { x: world[e].x + d[0] * k, y: world[e].y + d[1] * k, z: world[e].z - 0.06 });
  }
  return { body, seen, image, size };
}
const degrees = (a, b) => (Math.acos(Math.min(1, (a.x * b.x + a.y * b.y + a.z * b.z) / (Math.hypot(a.x, a.y, a.z) * Math.hypot(b.x, b.y, b.z)))) * 180) / Math.PI;

test('a camera that looks down, or a turned body, no longer bends the arms the wrong way, hips in the picture or not', () => {
  for (const hips of [0.99, 0.05]) {
    // leaned 8 degrees on top, as the tracker does
    const v = filmed({ pitch: 0.4 + (8 * Math.PI) / 180, yaw: 0.3, wrist: [0.2, -0.1, -0.18] }), image = v.image.map((p, i) => (i === 23 || i === 24 ? { ...p, visibility: hips } : p));
    const out = TP.createBody()(v.seen, image, v.size);
    for (const side of ['left', 'right']) for (const k of ['upper', 'fore']) {
      const truth = TP.armHint(v.body, side)[k], after = degrees(TP.armHint(out, side)[k], truth), before = degrees(TP.armHint(v.seen, side)[k], truth);
      assert.ok(after < 16 && after < before, `${side} ${k}: ${before} -> ${after}`);
    }
  }
});

test('how short a forearm looks corrects a tracker that gives every forearm the same depth', () => {
  const v = filmed({ pitch: (8 * Math.PI) / 180, wrist: [0.22, -0.18, -0.21], habit: true }), out = TP.createBody()(v.seen, v.image, v.size); // reaching at the camera
  for (const side of ['left', 'right']) {
    const truth = TP.armHint(v.body, side).fore, before = degrees(TP.armHint(v.seen, side).fore, truth), after = degrees(TP.armHint(out, side).fore, truth);
    assert.ok(after < 0.6 * before, `${side}: ${before} -> ${after}`);
  }
  assert.equal(TP.createBody()(null, v.image, v.size), null);
  assert.equal(TP.createBody()(v.seen.slice(0, 15), v.image, v.size).length, 15, 'missing joints: passed through');
});

test('with both hands over cubes, assist takes one cube at a time and still sorts them all', () => {
  const policy = TP.createTeleopPolicy(), ep = CR.runner.createEpisode(7003, { policy, maxTime: 60 }), pilot = TP.createPilot();
  let both = 0;
  while (!ep.done) {
    const free = ep.world.cubes.filter((c) => !c.heldBy && !CR.world.cubeInBin(ep.world, c)).sort((a, b) => a.pos.x - b.pos.x);
    for (const side of R.ARMS) {
      const held = ep.world.cubes.find((c) => c.heldBy === side), g = held ? CR.world.binFor(ep.world, held.color) : (side === 'left' ? free.at(-1) : free[0])?.pos || { x: side === 'left' ? 0.2 : -0.2, z: 0.2 };
      pilot.track('mimic', side, TP.clampTarget(side, { x: g.x, y: held ? 0.92 : 0.81, z: g.z }), ep.world.t);
    }
    pilot.command(ep, policy, { mode: 'mimic', assist: true });
    ep.queue = [];
    CR.runner.stepEpisode(ep);
    both += R.ARMS.every((a) => ep.world.cubes.some((c) => c.heldBy === a));
  }
  assert.equal(ep.success, true, ep.failure);
  assert.equal(both, 0);
});

test('between two cubes the assist waits longer before going down, and says so', () => {
  const wait = (spread) => {
    const policy = TP.createTeleopPolicy(), ep = CR.runner.createEpisode(7001, { policy, maxTime: 60 }), pilot = TP.createPilot(), [a, b, c] = ep.world.cubes;
    Object.assign(a.pos, { x: -0.1, z: 0.22 });
    Object.assign(b.pos, { x: -0.1 + spread, z: 0.22 });
    Object.assign(c.pos, { x: 0.3, z: 0.5 });
    let unsure = false;
    for (let i = 0; i < 600; i++) {
      pilot.track('mimic', 'right', { x: -0.1 + 0.045, y: 0.81, z: 0.22 }, ep.world.t);
      const o = pilot.command(ep, policy, { mode: 'mimic', assist: true }).right;
      unsure = unsure || !!o.unsure;
      if (o.stage === 'down') return { t: ep.world.t, cube: o.cube, unsure };
      ep.queue = [];
      CR.runner.stepEpisode(ep);
    }
    return null;
  };
  const alone = wait(0.3), between = wait(0.1);
  assert.equal(alone.cube, between.cube);
  assert.equal(alone.unsure, false);
  assert.equal(between.unsure, true);
  assert.ok(between.t > alone.t + 0.3, `${alone.t} vs ${between.t}`);
});

test('an arm that stops being driven on its way down does not block the other arm', () => {
  for (const mode of ['table', 'mimic']) {
    const { policy, ep, pilot } = started(), cube = ep.world.cubes[0], o = { mode, assist: true };
    const run = (side, s, until) => {
      for (let i = 0; i < s * W.SIM_HZ && !ep.done; i++) {
        pilot.track(mode, side, { ...cube.pos, y: 0.81 }, ep.world.t);
        const out = pilot.command(ep, policy, o);
        ep.queue = [];
        RN.stepEpisode(ep);
        if (until(out)) return true;
      }
      return false;
    };
    assert.ok(run('left', 6, (out) => out.left.stage === 'down'), `${mode}: the left arm starts down`);
    assert.ok(run('right', 8, () => cube.heldBy === 'right'), `${mode}: the right arm takes over`);
  }
});

test('table control: with the hand gone for a second, the robot goes to rest instead of staying on its last point', () => {
  const { policy, ep, pilot } = started(), away = { x: -0.35, y: 0.87, z: 0.4 }, o = { mode: 'table', assist: true };
  assert.equal(hold(ep, policy, pilot, 0.9, (t) => (t < 0.2 ? away : null), o).right.stage, 'move'); // a short dropout is bridged
  assert.equal(hold(ep, policy, pilot, 1, () => null, o).right.stage, 'rest');
});

test('changing from table control to copying arms does not drop a held cube', () => {
  const { policy, ep, pilot } = started(), cube = ep.world.cubes[0];
  hold(ep, policy, pilot, 4, () => (cube.heldBy ? { x: -0.3, y: 0.87, z: 0.25 } : { ...cube.pos, y: 0.87 }), { mode: 'table', assist: true });
  assert.equal(cube.heldBy, 'right');
  hold(ep, policy, pilot, 3, () => null, { mode: 'mimic', assist: true });
  assert.equal(cube.heldBy, 'right');
});

// ---- your hand on the robot's wrist and fingers ----
// 21 world landmarks of a hand (camera frame, person facing the camera): `along` = finger direction, `across` = pinky to index side.
function hand21(along, across, bend = 0) {
  const lm = [{ x: 0, y: 0, z: 0 }], n = [along[1] * across[2] - along[2] * across[1], along[2] * across[0] - along[0] * across[2], along[0] * across[1] - along[1] * across[0]];
  const at = (a, b, c = 0) => ({ x: along[0] * a + across[0] * b + n[0] * c, y: along[1] * a + across[1] * b + n[1] * c, z: along[2] * a + across[2] * b + n[2] * c });
  for (let i = 1; i <= 4; i++) lm[i] = at(0.02 * i, 0.03 + 0.012 * i);
  [5, 9, 13, 17].forEach((k, f) => {
    let [a, c] = [0.09, 0];
    lm[k] = at(a, 0.035 - 0.022 * f);
    for (let j = 1; j <= 3; j++) { const turn = (bend * (j < 2 ? 1 : 2)) / 2; [a, c] = [a + 0.025 * Math.cos(turn), c + 0.025 * Math.sin(turn)]; lm[k + j] = at(a, 0.035 - 0.022 * f, c); }
  });
  return lm;
}

test('hand pose: fingers and palm directions are right for both hands, and a fist reads as bent', () => {
  // arms hanging, thumbs forward (toward the camera, -z): fingers down, palms facing the thighs
  for (const side of R.ARMS) {
    const p = TP.handPose(hand21([0, 1, 0], [0, 0, -1]), side), inward = side === 'left' ? -1 : 1;
    assert.ok(p.finger.y < -0.98, `${side} fingers ${JSON.stringify(p.finger)}`);
    assert.ok(p.palm.x * inward > 0.99, `${side} palm ${JSON.stringify(p.palm)}`);
    for (const k of ['index', 'middle', 'ring', 'pinky']) assert.ok(p.curl[k] < 0.5 && TP.handPose(hand21([0, 1, 0], [0, 0, -1], 2), side).curl[k] > 1.5, `${side} ${k}`);
  }
});

// One tracked frame of a person whose arms are up in front of them, with the left hand seen.
function frame(along, across, hands = true) {
  const v = filmed({ wrist: [0.32, -0.42, -0.12] }), at = v.image[15], lm = hand21(along, across);
  return [v.seen, v.image, hands ? { landmarks: [lm.map((p) => ({ x: at.x + p.x / 2, y: at.y + p.y / 2 }))], worldLandmarks: [lm] } : { landmarks: [], worldLandmarks: [] }, v.size];
}

test('copy my arms: in free space the hint carries your hand, and a short loss of the hand keeps it', () => {
  const mimic = TP.createMimic();
  let out;
  for (let i = 0; i < 30; i++) out = mimic.track(...frame([0, -1, 0], [1, 0, 0]), i / 30);
  assert.equal(out.left.source, 'arm');
  assert.ok(out.left.hint.finger.y > 0.9, 'fingers up');
  assert.ok(out.left.hint.share > 0.5, `share ${out.left.hint.share}`);
  assert.ok(out.right.hint && !out.right.hint.finger, 'the other hand is not seen');
  assert.ok(mimic.track(...frame([0, -1, 0], [1, 0, 0], false), 1.1).left.hint.finger, 'kept over a blink');
  assert.ok(!mimic.track(...frame([0, -1, 0], [1, 0, 0], false), 2).left.hint.finger, 'dropped after that');
  const none = mimic.track(null, null, { landmarks: [] }, SIZE, 3);
  assert.deepEqual([none.left.source, none.left.target, none.left.hint], [null, null, null]);
});

test('copy my arms: over a cube the hand goes back to the grasp posture', () => {
  const hint = { upper: { x: 0, y: -1, z: 0 }, fore: { x: 0, y: 0, z: 1 }, finger: { x: 0, y: 1, z: 0 }, palm: { x: 0, y: 0, z: 1 }, curl: {}, share: 1 };
  const out = TP.freeHands({ left: hint, right: null }, { left: { stage: 'over' }, right: { stage: 'rest' } });
  assert.deepEqual(out, { left: { upper: hint.upper, fore: hint.fore }, right: null });
  assert.equal(TP.freeHands({ left: hint, right: hint }, { left: { stage: 'move' }, right: { stage: 'move' } }).left, hint);
});
