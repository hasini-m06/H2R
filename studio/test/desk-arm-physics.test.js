'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { deskArm: D, deskArmPhysics: P, world: W, deskArmLinkage: L } = require('../web/core/desk-arm-physics.js');

const map = D.createMapper(D.CONFIG);
const SECOND = Math.round(1 / P.STEP_S);
const JOINTS = D.CONFIG.joints.map((j) => j.name), BASE = D.CONFIG.joints[0];

// Step the desk towards one command, checking at every step that the pose is legal and the rods are free.
function run(desk, command, seconds, each = () => {}) {
  for (let i = 0; i < seconds * SECOND; i++) {
    P.step(desk, typeof command === 'function' ? command(desk) : command);
    assert.ok(P.legal(desk.q), `illegal pose ${JSON.stringify(desk.q)}`);
    assert.ok(P.wrist(desk.q).up >= 9.99, 'wrist above the table');
    each(desk);
  }
}
// The same for as long as the move takes at the firmware's 500 us/s, plus half a second to settle.
function go(desk, command, each) {
  const us = D.CONFIG.joints.map((j) => (Math.abs(command[j.name] - desk.q[j.name]) * (j.us_max - j.us_min)) / (j.max_deg - j.min_deg));
  run(desk, command, Math.max(...us) / 500 + 0.5, each);
}
const polar = (o) => { const [x, , z] = P.toMetres(o.pos ?? o); return { deg: (Math.atan2(-x, z) * 180) / Math.PI, mm: Math.hypot(x, z) * 1000 }; };
const cubeHeight = (c) => P.toMetres(c.pos)[1] * 1000;

const GRID = Array.from({ length: 101 * 21 }, (_, i) => { const up = (i % 101) / 50 - 1, reach = Math.floor(i / 101) / 20; return { ...map([0, up, reach]), up, reach }; });

// The hand a person must make for a claw position: only the mapper is used, as with the webcam or the sliders.
function handFor(target, height) {
  const side = target.deg / BASE.max_deg; // the mapper is symmetric about straight ahead
  let best = null;
  for (const q of GRID) {
    const { up, reach } = q, [x, y, z] = P.gripPoint(q), miss = Math.hypot(Math.hypot(x, z) - target.mm, y - height);
    if (!best || miss < best.miss) best = { miss, hand: [side, up, reach] };
  }
  assert.ok(best.miss < 6, `no hand position reaches ${JSON.stringify(target)} at ${height}: off by ${best.miss}`);
  return best.hand;
}
const command = (hand, gripper) => ({ ...map(hand), gripper });

// Scripted operator, no assist: over the cube, down, pinch, up, across, open.
function sortByHand(desk, cube, each) {
  const bin = W.binFor(desk.world, cube.color), from = polar(cube), to = polar(bin);
  const high = handFor(from, 45), low = handFor(from, 10), drop = handFor(to, 63);
  go(desk, command(high, 50), each);
  go(desk, command(low, 50), each);
  go(desk, command(low, 0), each);
  assert.equal(desk.held?.cube, cube, 'closing on the cube holds it');
  go(desk, command([high[0], drop[1], drop[2]], 0), each);
  assert.ok(cubeHeight(cube) > 40, `lifted: ${cubeHeight(cube)}`);
  go(desk, command(drop, 0), each);
  assert.equal(desk.held?.cube, cube, 'still held over the bin');
  go(desk, command(drop, 60), each);
  run(desk, command(drop, 60), 0.5, each);
}

test('reach: the claw gets down to a cube on the table, but only on a thin ring', () => {
  const radii = (h) => { const r = []; for (let mm = 60; mm < 240; mm += 0.5) if (P.poseAt(0, mm, h)) r.push(mm); return [r[0], r.at(-1)]; };
  const [near, far] = radii(P.CUBE_MM / 2);
  assert.ok(near > 200 && near < 204 && far > 209 && far < 213, `at cube height: ${near}-${far}`);
  const [binNear, binFar] = radii(63);
  assert.ok(binNear < 173 && binFar > 220, `over the bins: ${binNear}-${binFar}`);
  const lowest = P.gripPoint(map([0, -1, 0.5]))[1];
  assert.ok(lowest > 7 && lowest < 10, `lowest grip point ${lowest}`);
  const q = P.poseAt(20, 206, 40), [x, y, z] = P.gripPoint(q);
  assert.ok(Math.abs(Math.hypot(x, z) - 206) < 1e-6 && Math.abs(y - 40) < 1e-6 && q.base === 20, 'inverse matches forward');
});

test('every layout can be picked and sorted, and starts at rest', () => {
  for (let seed = 1; seed <= 50; seed++) {
    const desk = P.createDesk(seed);
    assert.equal(P.lost(desk), 0, `seed ${seed}`);
    assert.equal(P.sorted(desk), 0);
    const sides = [...desk.world.cubes, ...desk.world.bins].map((o) => polar(o).deg);
    assert.ok(Math.min(...sides.slice(0, 3)) < -15 && Math.max(...sides.slice(0, 3)) > 15, 'cubes on both sides');
    assert.ok(Math.min(...sides) < -60 && Math.max(...sides) > 60, 'bins out to both sides');
    for (const bin of desk.world.bins) { const p = polar(bin); assert.ok(P.poseAt(p.deg, p.mm, 63, 5), `bin at ${p.mm}`); }
  }
  assert.deepStrictEqual(P.createDesk(4).world.cubes, P.createDesk(4).world.cubes);
});

test('servo: ramps at the firmware speed, settles without overshoot, ignores changes inside its dead band', () => {
  const desk = P.createDesk(1), target = { ...D.HOME, base: 40 };
  let peak = 0;
  run(desk, target, 0.05);
  assert.ok(desk.q.base > 0 && desk.q.base < 4, `no jump: ${desk.q.base}`);
  run(desk, target, 1.6, (d) => { peak = Math.max(peak, d.q.base); });
  assert.ok(Math.abs(desk.q.base - 40) < 0.3 && peak < 40.3, `${desk.q.base} peak ${peak}`);
  const free = P.createDesk(1);
  run(free, target, 0.2);
  const from = free.q.base;
  run(free, target, 0.4);
  const speed = (free.q.base - from) / 0.4;
  assert.ok(Math.abs(speed - 500 / 11) < 2.5, `500 us/s is 45 deg/s, got ${speed}`);
  const { base } = desk.q;
  run(desk, { ...target, base: base + 0.3 }, 0.5);
  assert.equal(desk.q.base, base);
  run(desk, { ...target, base: base + 0.8 }, 0.5);
  assert.ok(desk.q.base > base + 0.5);
});

test('sweep: a hand moving left to right and back turns the base through its whole range, smoothly', () => {
  const desk = P.createDesk(1), sweep = BASE.max_deg - BASE.min_deg, seconds = sweep / (500 / 11); // the firmware's 500 us/s
  const at = (side) => ({ ...map([side, 0.2, 0.5]), gripper: 45 });
  run(desk, at(-1), seconds);
  assert.ok(Math.abs(desk.q.base - BASE.min_deg) < 0.5, `left end ${desk.q.base}`);
  for (const way of [1, -1]) { // the hand itself takes one second, much quicker than the arm can follow
    const from = desk.q.base;
    let t = 0, last = from, fastest = 0, back = 0, ends = 0;
    run(desk, () => at(way * Math.min(1, 2 * (t += P.STEP_S) - 1)), seconds + 0.5, (d) => {
      const moved = way * (d.q.base - last);
      fastest = Math.max(fastest, moved / P.STEP_S);
      back = Math.min(back, moved);
      if (Math.abs(d.q.base - from) < sweep - 0.5) ends = t;
      last = d.q.base;
    });
    assert.ok(Math.abs(desk.q.base - from) > sweep - 0.6, `${from} -> ${desk.q.base}`);
    assert.ok(Math.abs(ends - seconds) < 0.4, `${sweep} deg in ${ends} s, expected ${seconds}`);
    assert.ok(fastest < 75 && back > -0.02, `no jumps: ${fastest} deg/s, ${back} deg back`);
  }
});

test('load: weight is heaviest with links level, a cube adds to it, and nothing at rest is near stalling', () => {
  const level = P.weightLoad({ ...D.HOME, shoulder: 90, elbow: 90 }, false), held = P.weightLoad({ ...D.HOME, shoulder: 90, elbow: 90 }, true);
  assert.ok(P.weightLoad({ ...D.HOME, shoulder: 150 }, false).shoulder < level.shoulder);
  assert.ok(held.shoulder > level.shoulder && held.elbow > level.elbow);
  assert.ok(level.shoulder > 0.15 && held.shoulder < 0.35, `${level.shoulder}`);
  // same answer as the change in height of every mass: torque = d(potential energy)/d(angle)
  const q = { ...D.HOME, shoulder: 120, elbow: 70 }, up = (d) => P.wrist({ ...q, elbow: 70 + d }).up / 1000;
  const slope = (up(0.01) - up(-0.01)) / ((0.02 * Math.PI) / 180);
  assert.ok(Math.abs(P.weightLoad(q, false).elbow - ((9.81 * 0.034) * slope) / 0.177) < 1e-4);
});

test('rods and table are respected in mid-move, whatever the commands do', () => {
  const r = W.rng(7), desk = P.createDesk(2);
  for (let i = 0; i < 60; i++) {
    const q = map([r.range(-1, 1), r.next() < 0.4 ? -1 : r.range(-1, 1), r.next()]);
    run(desk, { ...q, gripper: r.range(0, 90) }, r.range(0.05, 0.6));
  }
  // commands no mapper would give: both would break a limit on the way or at the end
  const wild = P.createDesk(2);
  run(wild, { base: 0, shoulder: 90, elbow: 135, gripper: 0 }, 2);
  run(wild, { base: 0, shoulder: 90, elbow: 45, gripper: 0 }, 3);
  run(wild, { base: 999, shoulder: 999, elbow: -5, gripper: 200 }, 3);
  assert.ok(wild.q.base <= BASE.max_deg && wild.q.gripper <= 90);
});

test('a scripted hand path picks each cube and drops it in its own bin', () => {
  for (const seed of [1, 2, 3]) {
    const desk = P.createDesk(seed);
    desk.world.cubes.forEach((cube, n) => {
      sortByHand(desk, cube);
      assert.equal(P.sorted(desk), n + 1, `seed ${seed} ${cube.color}`);
    });
  }
});

test('the same path gives exactly the same result', () => {
  const end = () => { const desk = P.createDesk(3); sortByHand(desk, desk.world.cubes[0]); return JSON.stringify([desk.q, desk.world.cubes]); };
  assert.equal(end(), end());
});

test('claw: stops at the cube it holds, and matches the drawn claw', () => {
  const desk = P.createDesk(1), [cube] = desk.world.cubes, low = handFor(polar(cube), 10);
  go(desk, command(handFor(polar(cube), 45), 50));
  go(desk, command(low, 50));
  go(desk, command(low, 0));
  assert.equal(desk.held.cube, cube);
  assert.ok(desk.q.gripper > 20 && desk.q.gripper < 45, `${desk.q.gripper}`);
  assert.ok(desk.load.gripper > 0.5, 'squeezing');
  assert.ok(L.clawOpening(desk.q.gripper).gap_mm >= P.CUBE_MM, 'pads are not drawn inside the cube');
});

test('no grab: closed too soon, aimed beside the cube, or squeezing too weakly to lift it', () => {
  const start = () => { const desk = P.createDesk(1), [cube] = desk.world.cubes; return { desk, cube, low: handFor(polar(cube), 10), high: handFor(polar(cube), 45) }; };
  const closed = start();
  go(closed.desk, command(closed.high, 10));
  go(closed.desk, command(closed.low, 10));
  assert.equal(closed.desk.held, null, 'a closed claw cannot take a cube');
  assert.ok(P.wrist(closed.desk.q).up > 20, 'it stops on top of the cube');
  assert.ok(closed.desk.servo.shoulder.blocked || closed.desk.servo.elbow.blocked);

  const beside = start();
  const wide = [beside.low[0] - 16 / BASE.max_deg, beside.low[1], beside.low[2]];
  go(beside.desk, command([wide[0], ...beside.high.slice(1)], 50));
  go(beside.desk, command(wide, 50));
  go(beside.desk, command(wide, 0));
  assert.equal(beside.desk.held, null);

  const weak = start();
  go(weak.desk, command(weak.high, 50));
  go(weak.desk, command(weak.low, 50));
  const touch = P.contactAt(P.CUBE_MM / 2, 56);
  run(weak.desk, command(weak.low, touch - 0.1), 1);
  run(weak.desk, command(weak.high, touch - 0.1), 2);
  assert.ok(cubeHeight(weak.cube) < 15, `slipped back down: ${cubeHeight(weak.cube)}`);
});

test('the claw pushes a cube along the table instead of passing through it', () => {
  const desk = P.createDesk(1), [cube] = desk.world.cubes, deg = 36, shut = (d, mm) => ({ ...P.poseAt(d, 206, mm), gripper: 0 });
  desk.world.cubes = [cube];
  Object.assign(cube.pos, { x: -Math.sin(deg * Math.PI / 180) * 0.206 * P.SCALE, z: Math.cos(deg * Math.PI / 180) * 0.206 * P.SCALE });
  run(desk, shut(deg - 14, 45), 2.5);
  run(desk, shut(deg - 14, 10), 1.5);
  run(desk, shut(deg + 3, 10), 2);
  assert.equal(desk.held, null);
  assert.ok(polar(cube).deg > deg + 6, `pushed to ${polar(cube).deg}`);
  assert.ok(Math.abs(cubeHeight(cube) - 10) < 1.5, 'still flat on the table');
});

test('cubes stack, and a cube let go in the air falls and comes to rest', () => {
  const desk = P.createDesk(1), [a, b] = desk.world.cubes;
  // a little off centre: core/physics.js finds no contact between two cubes lined up to the last decimal
  Object.assign(b, { pos: { x: a.pos.x + 0.004, y: a.pos.y + W.CUBE + 0.01, z: a.pos.z - 0.003 }, rot: { ...a.rot }, resting: false });
  run(desk, D.HOME, 2);
  assert.ok(b.resting && Math.abs(cubeHeight(b) - 30) < 1, `stacked at ${cubeHeight(b)}`);
  const [, , c] = desk.world.cubes, low = handFor(polar(c), 10), high = handFor(polar(c), 100);
  go(desk, command(handFor(polar(c), 45), 50));
  go(desk, command(low, 50));
  go(desk, command(low, 0));
  go(desk, command(high, 0));
  assert.ok(cubeHeight(c) > 85);
  run(desk, command(high, 60), 2);
  assert.ok(c.resting && cubeHeight(c) < 11, `${cubeHeight(c)}`);
});

test('grab assist: pointing roughly at a cube, then at its bin, sorts it; it never changes your command', () => {
  for (let seed = 1; seed <= 6; seed++) {
    const desk = P.createDesk(seed);
    for (const cube of [...desk.world.cubes]) {
      const from = polar(cube), to = polar(W.binFor(desk.world, cube.color));
      const aim = (p, height) => Object.freeze(command(handFor(p, height), 45));
      const near = aim({ deg: from.deg + 4, mm: 206 }, 60), away = aim({ deg: to.deg + 5, mm: to.mm - 5 }, 70);
      run(desk, (d) => P.assist(d, near), 6);
      assert.equal(desk.held?.cube, cube, `seed ${seed} picks ${cube.color}`);
      run(desk, (d) => P.assist(d, away), 5);
    }
    assert.equal(P.sorted(desk), 3, `seed ${seed}`);
  }
});

test('assist only ever asks for legal poses', () => {
  const r = W.rng(5), desk = P.createDesk(9);
  for (let i = 0; i < 40; i++) {
    const wish = command([r.range(-1, 1), r.range(-1, 1), r.next()], r.range(0, 90));
    run(desk, (d) => { const q = P.assist(d, wish); assert.ok(P.legal(q) && JOINTS.every((n) => Number.isFinite(q[n]))); return q; }, 1);
  }
});

test('lost: a cube knocked off the ring is reported', () => {
  const desk = P.createDesk(1);
  desk.world.cubes[0].pos.z += 0.12;
  assert.equal(P.lost(desk), 1);
});
