'use strict';
const test = require('node:test');
const assert = require('node:assert');
require('../web/core/desk-arm.js');
const D = globalThis.CR.deskArm;
const FIX = require('./fixtures/desk-arm-parity.json'); // produced by the original Python (robot-arm)
const { joints, arm } = D.CONFIG;

function near(got, want, tol, label) {
  assert.equal(got.length, want.length, label);
  want.forEach((w, i) => assert.ok(Math.abs(got[i] - w) <= tol, `${label}[${i}]: ${got[i]} != ${w}`));
}

// MediaPipe tasks-vision result shapes, filled only at the landmarks used.
function marks(size, table, keys) {
  return Array.from({ length: size }, (_, i) => Object.fromEntries(keys.map((k, n) => [k, table[i]?.[n] ?? 0])));
}
function results({ world, image, hands }) {
  const seen = Object.keys(world).length > 0;
  return [
    { worldLandmarks: seen ? [marks(33, world, ['x', 'y', 'z', 'visibility'])] : [], landmarks: seen ? [marks(33, image, ['x', 'y'])] : [] },
    { landmarks: hands.map((h) => marks(21, { 0: h.at }, ['x', 'y'])), worldLandmarks: hands.map((h) => marks(21, h.world, ['x', 'y', 'z'])) },
  ];
}

test('config, default profile and training steps are the Python ones', () => {
  assert.deepStrictEqual(D.CONFIG, FIX.config);
  assert.deepStrictEqual(D.DEFAULT_PROFILE, FIX.profile);
  assert.deepStrictEqual(D.STEPS.map((s) => [s.name, s.kind, s.title]), FIX.steps);
  assert.deepStrictEqual(D.HOME, { base: 0, shoulder: 135, elbow: 90, gripper: 45 });
});

test('parity: observe', () => {
  FIX.observe.forEach((c, n) => {
    const got = D.observe(...results(c)), want = c.out;
    assert.deepStrictEqual(Object.keys(got).sort(), Object.keys(want).sort(), `case ${n}`);
    if (want.problem) return assert.equal(got.problem, want.problem);
    near(got.point, want.point, 1e-6, `point ${n}`);
    near(got.joints.flatMap((j) => [j.x, j.y]), want.joints.flat(), 1e-6, `joints ${n}`);
    if ('pinch' in want) near([got.pinch], [want.pinch], 1e-6, `pinch ${n}`);
  });
});

test('observe: missing results, missing visibility and non-numbers are a problem, not a pose', () => {
  const [pose, hand] = results(FIX.observe[1]);
  for (const p of [null, undefined, {}]) assert.equal(D.observe(p, null).problem, 'nobody in view');
  assert.ok(D.observe(pose, null).point, 'no hand result is fine');
  const broken = (change) => ({ ...pose, worldLandmarks: [pose.worldLandmarks[0].map((p, i) => (i === 16 ? { ...p, ...change } : p))] });
  assert.ok(D.observe(broken({ visibility: undefined }), hand).problem);
  assert.ok(D.observe(broken({ x: NaN }), hand).problem);
});

test('parity: filter', () => {
  FIX.filter.forEach((c, n) => {
    const steady = D.createFilter();
    c.points.forEach((p, i) => {
      const got = steady(p, c.times[i]);
      if (c.out[i] === null) assert.equal(got, null, `case ${n} frame ${i}`);
      else near(got, c.out[i], 1e-6, `case ${n} frame ${i}`);
    });
  });
});

test('parity: fit', () => {
  for (const c of FIX.fit) {
    if (c.error) {
      assert.throws(() => D.fit(c.poses), { message: c.error });
      continue;
    }
    const got = D.fit(c.poses);
    for (const k of Object.keys(c.profile)) near(got[k], c.profile[k], 1e-6, k);
  }
});

test('fit: similar, missing or non-numeric training poses are refused', () => {
  const same = Object.fromEntries(D.STEPS.map((s) => [s.name, s.kind === 'point' ? [0.1, 0, 0.4] : 0.5]));
  assert.throws(() => D.fit(same), /too similar/);
  assert.throws(() => D.fit({}), /Missing/);
  const good = FIX.fit[0].poses;
  assert.throws(() => D.fit({ ...good, high: [0.1, NaN, 0.2] }), /too similar/);
});

test('parity: toRobot and grip', () => {
  for (const c of FIX.range) {
    near(D.toRobot(c.point, c.profile), c.robot, 1e-6, 'toRobot');
    near([D.grip(c.ratio, c.profile)], [c.grip], 0.01, 'grip');
  }
});

test('parity: mapper, pulses and frame', () => {
  const map = D.createMapper(D.CONFIG);
  for (const c of FIX.map) {
    const a = map(c.hand);
    near([a.base, a.shoulder, a.elbow], [c.angles.base, c.angles.shoulder, c.angles.elbow], 0.01, `${c.hand}`);
    const pulses = D.toPulses({ ...a, gripper: 45 }, D.CONFIG);
    assert.deepStrictEqual(pulses, c.pulses);
    assert.equal(D.frame(pulses), c.frame);
  }
  for (const c of FIX.pulses) {
    if (c.error) assert.throws(() => D.toPulses(c.angles, D.CONFIG), /bind/);
    else {
      assert.deepStrictEqual(D.toPulses(c.angles, D.CONFIG), c.pulses, JSON.stringify(c.angles));
      assert.equal(D.frame(c.pulses), c.frame);
    }
  }
  assert.throws(() => D.toPulses({ ...D.HOME, base: NaN }, D.CONFIG));
  assert.throws(() => D.toPulses({}, D.CONFIG));
});

const tipHeight = (a) => {
  const rad = Math.PI / 180;
  return -arm.upper_mm * Math.cos(a.shoulder * rad) - arm.fore_mm * Math.cos(a.elbow * rad);
};

const NANO_US = [[500, 2500], [1000, 2000], [1000, 2000], [1000, 2000]]; // LO / HI in the Nano sketch

test('every hand position is inside joint and rod limits and gives legal pulses', () => {
  const map = D.createMapper(D.CONFIG), { sign, min, max } = D.CONFIG.link_us;
  for (let side = -1; side <= 1; side += 0.25) {
    for (let up = -1; up <= 1; up += 0.05) {
      for (let reach = 0; reach <= 1; reach += 0.125) {
        const a = map([side, up, reach]);
        for (const j of joints.slice(0, 3)) assert.ok(a[j.name] >= j.min_deg - 1e-9 && a[j.name] <= j.max_deg + 1e-9, `${j.name} ${a[j.name]}`);
        assert.ok(a.shoulder >= a.elbow - 1e-9, 'elbow up');
        const pulses = D.toPulses({ ...a, gripper: 45 }, D.CONFIG);
        pulses.forEach((us, i) => assert.ok(Number.isInteger(us) && us >= NANO_US[i][0] && us <= NANO_US[i][1], `${i}: ${us}`));
        const total = pulses[1] + sign * pulses[2];
        assert.ok(total >= min - 1 && total <= max + 1, `rods ${total}`);
      }
    }
  }
});

test('the base turns the full 180 degrees, and a hand at the breastbone already turns it well to the left', () => {
  const map = D.createMapper(D.CONFIG), base = (right) => map(D.toRobot([right, -0.2, 0.5], D.DEFAULT_PROFILE)).base;
  assert.equal(base(-0.35), -90);
  assert.equal(base(0.6), 90);
  assert.ok(base(-0.3) < -60, `${base(-0.3)}`);
});

test('the gripper only goes up as the hand goes up', () => {
  const map = D.createMapper(D.CONFIG);
  for (let reach = 0; reach <= 1; reach += 0.25) {
    let last = -Infinity;
    for (let i = 0; i <= 200; i++) {
      const h = tipHeight(map([0, i / 100 - 1, reach]));
      assert.ok(h > last, `reach ${reach} step ${i}: ${h} <= ${last}`);
      last = h;
    }
  }
});

test('createMapper refuses limits no pose can satisfy', () => {
  assert.throws(() => D.createMapper({ ...D.CONFIG, link_us: { sign: -1, min: 5000, max: 6000 } }), /no shoulder\/elbow pose/);
});

test('mapper is fast enough to run every video frame', () => {
  const map = D.createMapper(D.CONFIG);
  for (let i = 0; i < 100; i++) map([0, 0, 0.5]); // warm up the JIT
  const times = Array.from({ length: 500 }, (_, i) => {
    const start = performance.now();
    map([0, i / 250 - 1, 0.5]);
    return performance.now() - start;
  }).sort((a, b) => a - b);
  assert.ok(times[250] < 1, `median ${times[250].toFixed(3)} ms`); // median: one pause on a busy machine is not our speed
});
