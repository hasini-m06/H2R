// Physical realism of the robot and its grasp: servo dynamics, compliant friction-limited grasp, hand collider,
// finger alignment, and that the task still gets done. Run from the code-red folder: node --test
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'interact']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const RB = CR.robot, W = CR.world;
const DT = 1 / W.SIM_HZ;
const ZERO = { perceptionNoise: 0, calibrationBias: 0, policyResidual: 0 };
const D = CR.runner.DEFAULTS;
const STRESS = { perceptionNoise: D.perceptionNoise * 3, calibrationBias: D.calibrationBias * 3, policyResidual: D.policyResidual * 3 };
const stepUntil = (ep, pred, limit = 4000) => { for (let i = 0; i < limit && !ep.done && !pred(ep); i++) CR.runner.stepEpisode(ep); };
const hasEvent = (ep, type) => ep.events.some((e) => e.type === type);

// A scripted policy: every control step returns the same joint/grip goals, which the test can change.
function scripted(ep, goal) {
  ep.policy = {
    getAction: () => ({ action: Array.from({ length: 16 }, () => RB.toAction43(goal.q, goal.grip)), meta: { latencyMs: 0 } }),
  };
  ep.queue = [];
}
const homeGoal = () => ({ q: { left: RB.homeQ('left'), right: RB.homeQ('right') }, grip: { left: 0, right: 0 } });
const settleFor = (ep, steps) => { for (let i = 0; i < steps; i++) CR.runner.stepEpisode(ep); };

// ---- 1. servo dynamics ----
function stepResponse(lim, size, n = 240) {
  let q = 0, qd = 0, peak = 0, maxJump = 0, peakQd = 0;
  const qds = [];
  for (let i = 0; i < n; i++) {
    const s = RB.servoStep(q, qd, size, DT, lim);
    maxJump = Math.max(maxJump, Math.abs(s.qd - qd));
    [q, qd] = [s.q, s.qd];
    peak = Math.max(peak, q);
    peakQd = Math.max(peakQd, qd);
    qds.push(qd);
  }
  return { q, qd, peak, maxJump, peakQd, qds };
}

for (const [name, lim, sizes] of [['joint', RB.JOINT_SERVO, [0.02, 0.2, 0.5, 1.0, 2.0]], ['grip', RB.GRIP_SERVO, [0.1, 0.5, 1.0]]]) {
  test(`servo (${name}): a step target ramps velocity up and down, no jumps, overshoot < 2%, settles`, () => {
    for (const size of sizes) {
      const r = stepResponse(lim, size);
      assert.ok(r.maxJump <= 2 * lim.acc * DT + 1e-9, `${name} ${size}: velocity jump ${r.maxJump}`);
      assert.ok(r.peak <= size * 1.02, `${name} ${size}: overshoot ${(r.peak / size - 1) * 100}%`);
      assert.ok(Math.abs(r.q - size) < 1e-4 * Math.max(1, size) && Math.abs(r.qd) < 1e-3, `${name} ${size}: settled at ${r.q}, ${r.qd}`);
      assert.ok(r.peakQd <= lim.vel + 1e-9);
      const i = r.qds.indexOf(r.peakQd);
      assert.ok(r.qds[r.qds.length - 1] < 0.01 * r.peakQd, 'velocity falls back to rest');
      if (size >= 0.5) assert.ok(r.qds[0] < r.peakQd && i > 0 && i < 100, 'velocity rises to a peak, then falls');
    }
  });
}

test('servo: the robot arm and the planner share one servo, and an arm can start moving from rest smoothly', () => {
  const robot = RB.makeRobot(), q0 = robot.q.left.slice();
  assert.deepEqual(robot.qd.left, [0, 0, 0]);
  robot.target.left = q0.map((v) => v + 0.5);
  const im = { q: { left: robot.q.left.slice() }, qd: { left: [0, 0, 0] }, grip: { left: 0 }, gripVel: { left: 0 } };
  for (let i = 0; i < 30; i++) {
    RB.stepRobot(robot, DT);
    RB.servoArm(im, 'left', robot.target.left, 0, DT);
  }
  assert.deepEqual(im.q.left, robot.q.left, 'planner rollout == plant');
  assert.ok(Math.abs(robot.qd.left[0]) < RB.MAX_JOINT_ACC * DT * 1.01, 'first step cannot exceed the acceleration limit');
});

// ---- 2. compliant, friction-limited grasp ----
test('grasp hold: in steady transport the cube lags the grip point < 5 mm and sags < 3 mm', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  let lag = 0, sag = 0, samples = 0, prev = null, last = null;
  while (!ep.done) {
    CR.runner.stepEpisode(ep);
    const c = ep.world.cubes.find((x) => RB.ARMS.includes(x.heldBy));
    if (!c || !ep.grasps[c.color].lifted || ep.robot.grip[c.heldBy] < 0.95) { prev = last = null; continue; }
    const o = c.grip.offset, ee = RB.fk(c.heldBy, ep.robot.q[c.heldBy]).ee, from = last || ee, hand = ['x', 'y', 'z'].map((k) => (ee[k] - from[k]) / DT);
    last = ee;
    const accel = prev ? Math.hypot(...hand.map((v, i) => (v - prev[i]) / DT)) : Infinity;
    prev = hand.slice();
    if (accel > 1) continue; // steady state: the hand is not accelerating
    samples += 1;
    lag = Math.max(lag, Math.hypot(c.pos.x - ee.x - o.x, c.pos.z - ee.z - o.z));
    sag = Math.max(sag, ee.y + o.y - c.pos.y);
  }
  assert.ok(samples > 20, `steady samples ${samples}`);
  assert.ok(lag < 0.005, `lag ${lag * 1000} mm`);
  assert.ok(sag < 0.003 && sag > 0, `sag ${sag * 1000} mm`);
});

test('held cube: a twisted orientation springs back while the cube stays held', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'lift'));
  const cube = ep.world.cubes.find((c) => c.heldBy);
  assert.ok(cube.grip && cube.grip.strength > 0.9 && cube.heldBy);
  cube.spin = [3, 0, 0]; // knock its orientation: the angular spring must pull it back, not let it spin freely
  settleFor(ep, 30);
  assert.ok(Math.abs(cube.rot.w) > 0.99 && cube.heldBy, `rot ${JSON.stringify(cube.rot)}`);
});

test('a huge commanded acceleration makes the cube slip and logs a slip (not a release)', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'lift'));
  const arm = ep.world.cubes.find((c) => c.heldBy).heldBy, color = ep.events.find((e) => e.type === 'grasp').color;
  const goal = homeGoal();
  scripted(ep, goal);
  goal.grip[arm] = 1;
  const ee = RB.fk(arm, ep.robot.q[arm]).ee;
  goal.q[arm] = RB.ik(arm, { x: ee.x, y: ee.y + 0.12, z: ee.z }).q; // a step command 12 cm up: the arm accelerates at its limit
  for (let i = 0; i < 120 && !hasEvent(ep, 'slip'); i++) CR.runner.stepEpisode(ep);
  assert.ok(hasEvent(ep, 'slip'), 'no slip when the hand lifts at the arm acceleration limit');
  const cube = ep.world.cubes.find((c) => c.color === color);
  assert.equal(cube.heldBy, null);
  assert.ok(ep.pendingRelease.has(cube));
  assert.ok(!hasEvent(ep, 'release'), 'a slip is not a deliberate release');
});

test('after a forced grip loss (grip target jerked 3 cm) the stock policy re-grasps and finishes', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'lift'));
  const held = ep.world.cubes.find((c) => c.heldBy);
  held.grip.offset = { ...held.grip.offset, x: held.grip.offset.x + 0.03 }; // jerk the target away: a 3 cm disturbance
  stepUntil(ep, () => false, 12000);
  assert.ok(hasEvent(ep, 'slip'));
  assert.equal(ep.success, true, String(ep.failure));
});

test('bumpGrasp releases the cube with an impulse and logs a bump', () => {
  const ep = CR.runner.createEpisode(1847, ZERO);
  stepUntil(ep, (e) => hasEvent(e, 'grasp'));
  const cube = ep.world.cubes.find((c) => c.heldBy);
  assert.equal(CR.interact.bumpGrasp(ep), true);
  assert.equal(cube.heldBy, null);
  assert.equal(cube.grip, null);
  assert.ok(ep.events.some((e) => e.type === 'disturbance' && e.kind === 'bump'));
  assert.ok(cube.vel[1] > 0.3, 'the bump pops it upward');
});

// ---- 3. arms and hands are solid ----
// Drives one hand's grasp point in a straight line at 0.4 m/s with the real servo, contact and cube steps.
function drive(ep, arm, from, to, onStep = () => {}) {
  const goal = homeGoal();
  scripted(ep, goal);
  const go = (p) => { goal.q[arm] = RB.ik(arm, p).q; ep.queue = []; CR.runner.stepEpisode(ep); onStep(ep); };
  for (let i = 0; i < 90; i++) go({ ...from, y: 0.92 });
  for (let i = 0; i < 60; i++) go(from);
  const n = Math.ceil(Math.hypot(to.x - from.x, to.y - from.y, to.z - from.z) / (0.4 * DT));
  for (let i = 1; i <= n + 60; i++) { const k = Math.min(1, i / n); go({ x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k, z: from.z + (to.z - from.z) * k }); }
  return RB.fk(arm, ep.robot.q[arm]).ee;
}
const CLEAR = { red: { x: -0.18, z: 0.19 }, blue: { x: -0.08, z: 0.19 }, yellow: { x: -0.18, z: 0.26 } }; // out of the left hand's way
const solidEpisode = (cubes = CLEAR) => CR.runner.createEpisode(1847, { ...ZERO, layout: { cubes }, maxTime: 60 });
// Deepest overlap (m) of any arm sphere with the table and bin walls.
function overlap(ep) {
  let worst = 0;
  for (const arm of RB.ARMS) for (const { p, r } of ep.body.spheres[arm]) for (const b of CR.physics.statics(ep.world)) worst = Math.max(worst, -CR.handPhysics.boxGap(p, r, b.c, b.h).gap);
  return worst;
}

test('solid hand: driven at a bin, it stops at the front wall instead of going through', () => {
  const ep = solidEpisode(), bin = ep.world.bins[2];
  let worst = 0;
  const ee = drive(ep, 'left', { x: bin.x, y: 0.79, z: 0.2 }, { x: bin.x, y: 0.79, z: bin.z }, (e) => { worst = Math.max(worst, overlap(e)); });
  assert.ok(ee.z < bin.z - 0.05 || ee.y > 0.8, `went through to z ${ee.z} at y ${ee.y}`); // it may slide up and over, never through
  assert.ok(worst < 0.003, `overlap ${worst * 1000} mm`);
  assert.ok(ep.body.spheres.left.every(({ p }) => p[1] > W.TABLE.top + W.BIN.height || p[2] < bin.z - W.BIN.inner), 'no part of the hand is inside the bin');
});

test('solid hand: driven down into a bin or the table, it stops on top', () => {
  for (const [name, x, z] of [['bin', 0.16, W.BIN.z], ['table', 0.16, 0.2]]) {
    const ep = solidEpisode();
    let worst = 0;
    const ee = drive(ep, 'left', { x, y: 0.9, z }, { x, y: 0.68, z }, (e) => { worst = Math.max(worst, overlap(e)); });
    assert.ok(ee.y > (name === 'bin' ? W.TABLE.top + 0.04 : W.TABLE.top), `${name}: stopped at y ${ee.y}`);
    assert.ok(worst < 0.003, `${name}: overlap ${worst * 1000} mm`);
  }
});

test('solid hand: sweeping through a free cube pushes it along the table, not held and not launched', () => {
  const ep = solidEpisode({ ...CLEAR, blue: { x: 0.08, z: 0.2 } }), cube = ep.world.cubes.find((c) => c.color === 'blue');
  let top = 0;
  drive(ep, 'left', { x: 0.24, y: 0.79, z: 0.2 }, { x: 0.03, y: 0.79, z: 0.2 }, () => { top = Math.max(top, cube.pos.y); });
  assert.ok(cube.pos.x < 0.06, `cube at x ${cube.pos.x}`);
  assert.equal(cube.heldBy, null);
  assert.ok(top < W.TABLE.top + W.CUBE, `cube rose to ${top}`);
});

test('solid hand: a hand passing above a cube leaves it alone', () => {
  const ep = solidEpisode({ ...CLEAR, blue: { x: 0.12, z: 0.2 } }), cube = ep.world.cubes.find((c) => c.color === 'blue');
  drive(ep, 'left', { x: 0.24, y: 0.9, z: 0.2 }, { x: 0.05, y: 0.9, z: 0.2 });
  assert.ok(Math.hypot(cube.pos.x - 0.12, cube.pos.z - 0.2) < 0.001);
});

test('solid hand: over whole episodes no arm goes into the table or a bin, and no cube is pressed into the table', () => {
  for (const [seed, noise] of [[1847, {}], [1848, {}], [1876, STRESS]]) { // 1876: a bad aim used to press a cube 11 mm into the table
    const ep = CR.runner.createEpisode(seed, noise);
    let worst = 0, sunk = 0;
    while (!ep.done) {
      CR.runner.stepEpisode(ep);
      worst = Math.max(worst, overlap(ep));
      for (const c of ep.world.cubes) sunk = Math.max(sunk, W.TABLE.top + W.CUBE / 2 - c.pos.y);
    }
    assert.ok(ep.success, `seed ${seed}`);
    assert.ok(sunk < 0.003, `seed ${seed}: cube ${sunk * 1000} mm into the table`);
    assert.ok(worst < 0.003, `seed ${seed}: overlap ${worst * 1000} mm`);
  }
});

// ---- 4. alignment ----
function closeOver(offset, seedWorld = 1847) {
  const ep = CR.runner.createEpisode(seedWorld, ZERO), arm = 'left';
  const cube = ep.world.cubes[0], goal = homeGoal();
  scripted(ep, goal);
  const at = (dy) => RB.ik(arm, { x: cube.pos.x + offset.x, y: cube.pos.y + dy + (offset.y || 0), z: cube.pos.z + offset.z }).q;
  goal.q[arm] = at(0.1);
  settleFor(ep, 150);
  goal.q[arm] = at(0);
  settleFor(ep, 60);
  goal.grip[arm] = 1;
  settleFor(ep, 60);
  return ep;
}

test('alignment: closing 3 cm off-centre is a miss, centred is a grasp', () => {
  const off = closeOver({ x: 0.03, z: 0 }), onCentre = closeOver({ x: 0, z: 0 });
  assert.ok(hasEvent(off, 'miss') && !hasEvent(off, 'grasp'));
  assert.ok(off.world.cubes.every((c) => !c.heldBy));
  assert.ok(hasEvent(onCentre, 'grasp') && !hasEvent(onCentre, 'miss'));
  const inside = closeOver({ x: 0.01, z: 0.005 });
  assert.ok(hasEvent(inside, 'grasp'), 'within the finger gap still grasps');
});

test('alignment: a cube too high or low in the hand is a miss too', () => {
  assert.ok(hasEvent(closeOver({ x: 0, z: 0, y: 0.035 }), 'miss'));
});

// ---- 5. determinism and task performance ----
test('same seed gives identical events under stress noise', () => {
  const run = () => {
    const ep = CR.runner.createEpisode(1850, STRESS);
    stepUntil(ep, () => false, 12000);
    return ep.events;
  };
  assert.deepEqual(run(), run());
});

test('task performance over 100 episodes from seed 1847: nominal >= 98%, zero noise 100%, stress >= 80%', () => {
  const nominal = CR.runner.runBatch(100, 1847).summary, zero = CR.runner.runBatch(100, 1847, ZERO).summary;
  const stress = CR.runner.runBatch(100, 1847, STRESS).summary;
  assert.ok(nominal.successRate >= 0.98, `nominal ${nominal.successRate}`);
  assert.equal(zero.successRate, 1);
  assert.ok(stress.successRate >= 0.8, `stress ${stress.successRate}`);
});

test('bump recovery sweep: the robot recovers from a bump 15 steps after the first grasp in >= 97% of 60 seeds', () => {
  let ok = 0;
  for (let s = 1847; s < 1907; s++) {
    const ep = CR.runner.createEpisode(s);
    stepUntil(ep, (e) => hasEvent(e, 'grasp'));
    settleFor(ep, 15);
    CR.interact.bumpGrasp(ep);
    stepUntil(ep, () => false, 12000);
    if (ep.success) ok += 1;
  }
  assert.ok(ok >= 58, `${ok}/60`);
});

test('recorded dataset rows are the policy\'s own 20 Hz actions, not the blended setpoints', () => {
  const ep = CR.runner.createEpisode(1847, { record: true });
  const actions = [], round = (v) => +v.toFixed(5);
  while (ep.rows.length < 30) {
    const calls = ep.policyCalls;
    CR.runner.stepEpisode(ep);
    if (ep.policyCalls !== calls) actions.push(...ep.lastCall.action.slice(0, CR.groot.EXEC_STEPS));
  }
  ep.rows.forEach((row, i) => assert.deepEqual(row.action, actions[i].map(round)));
});

// ---- finger motion ----
const HP = globalThis.CR.handPhysics, FINGER_NAMES = ['thumb', 'index', 'middle', 'ring', 'pinky'];

test('fingers: they speed up and brake like a real hand, never all as one, and rest on a held cube instead of trembling', () => {
  const ep = CR.runner.createEpisode(1847), last = {}, turns = { n: 0 };
  let apart = 0;
  while (!ep.done) {
    CR.runner.stepEpisode(ep);
    for (const side of RB.ARMS) {
      const now = ep.body.closure[side], o = last[side], held = ep.world.cubes.some((c) => c.heldBy === side);
      apart = Math.max(apart, ...FINGER_NAMES.map((f) => Math.abs(now[f] - now.index)));
      const v = Object.fromEntries(FINGER_NAMES.map((f) => [f, o ? (now[f] - o.at[f]) / DT : 0])), dir = o ? { ...o.dir } : {};
      for (const f of FINGER_NAMES) {
        assert.ok(now[f] >= 0 && now[f] <= 1 && Math.abs(v[f]) <= HP.CLOSING.vel + 1e-6, `${f} closure ${now[f]} speed ${v[f]}`);
        // only a contact may stop a finger at once; nothing may start one at once
        if (o && Math.abs(v[f]) > Math.abs(o.v[f])) assert.ok(Math.abs(v[f] - o.v[f]) <= 2 * HP.CLOSING.acc * DT + 1e-6, `${f} jumped to ${v[f]}`);
        if (Math.abs(v[f]) < 0.3) continue;
        if (held && ep.robot.grip[side] > 0.95 && dir[f] === -Math.sign(v[f])) turns.n++;
        dir[f] = Math.sign(v[f]);
      }
      last[side] = { at: { ...now }, v, dir };
    }
  }
  assert.ok(ep.success);
  assert.ok(apart > 0.1, `fingers at most ${apart} apart`);
  assert.ok(turns.n <= 15, `${turns.n} changes of direction while holding`); // about 50 before the fingers rested
});

test('fingers: copying a hand that appears, clenches and disappears never snaps them', () => {
  const robot = RB.makeRobot(), body = HP.create(robot), world = { ...CR.world.makeWorld(1847), cubes: [] };
  const fist = { index: 1.9, middle: 1.9, ring: 1.9, pinky: 1.9, thumb: 1 }, flat = { index: 0.2, middle: 0.2, ring: 0.2, pinky: 0.2, thumb: 0 };
  const arm = { upper: { x: 0, y: -1, z: 0 }, fore: { x: 0, y: 0, z: 1 } };
  const at = Object.fromEntries(RB.ARMS.map((a) => [a, RB.fk(a, robot.q[a]).ee]));
  let was = body.q, worst = 0;
  for (let i = 0; i < 180; i++) {
    const curl = i < 30 ? null : i < 90 ? fist : i < 130 ? flat : null, hint = curl ? { ...arm, curl } : arm;
    HP.step(body, world, robot, at, { left: hint, right: hint }, DT);
    for (const n of Object.keys(body.q)) if (/proximal/.test(n)) worst = Math.max(worst, Math.abs(body.q[n] - was[n]) / DT);
    was = body.q;
  }
  assert.ok(worst > 2 && worst < 8, `fastest finger joint ${worst} rad/s`);
});

test('openGrip: fingers come down bent when a bin or another cube is right behind the one to pick', () => {
  const cube = { x: 0.1, y: 0.775, z: 0.12 };
  assert.equal(RB.openGrip(cube, [cube]), 0);
  assert.equal(RB.openGrip(cube, [cube, { x: 0.1, y: 0.775, z: 0.3 }]), 0);
  assert.ok(RB.openGrip(cube, [cube, { x: 0.11, y: 0.775, z: 0.175 }]) > 0);
  assert.ok(RB.openGrip({ ...cube, z: 0.26 }) > 0);
});
