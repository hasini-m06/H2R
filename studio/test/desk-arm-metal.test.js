'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { deskArm: D, deskArmMetal: M, deskArmPhysics: P, world: W } = require('../web/core/desk-arm-physics.js');

const arm = M.createArm(), S = P.createSim(arm), SECOND = Math.round(1 / P.STEP_S);
const near = (got, want, tol, label) => assert.ok(Math.abs(got - want) <= tol, `${label}: ${got}, expected ${want}`);
const without = (...names) => M.createArm({ ...M.CONFIG, joints: M.CONFIG.joints.filter((j) => !names.includes(j.name)) });
const wish = (o) => ({ heading: 0, upper: 20, fore: 10, hand: 0, roll: 0, ...o });
const polar = (o) => { const [x, , z] = S.toMetres(o.pos ?? o); return { deg: (Math.atan2(-x, z) * 180) / Math.PI, mm: Math.hypot(x, z) * 1000 }; };

// ---- a person facing the camera: MediaPipe world x = image right (their left), y down, z away from the camera ----
const SIZE = { w: 640, h: 480 }, F = 0.75 * 640;
function person(upper, fore, { palm = [1, 0, 0], point = fore } = {}) { // directions as [right, up, ahead] of the person
  const cam = ([r, u, a]) => [-r, -u, -a], add = (p, v, k) => p.map((c, i) => c + k * v[i]), unit = (v) => v.map((c) => c / Math.hypot(...v));
  const world = Array.from({ length: 33 }, () => [0, 0, 0]), lean = Math.tan((8 * Math.PI) / 180); // the tracker tips an upright torso this much
  world[23] = [0.1, 0, 0]; world[24] = [-0.1, 0, 0]; world[11] = [0.17, -0.5, -0.5 * lean]; world[12] = [-0.17, -0.5, -0.5 * lean];
  world[14] = add(world[12], cam(unit(upper)), 0.27); world[16] = add(world[14], cam(unit(fore)), 0.25);
  world[13] = add(world[11], [0, 1, 0], 0.27); world[15] = add(world[13], [0, 1, 0], 0.25);
  const shot = ([x, y, z]) => ({ x: 0.5 + (F * x) / (z + 1.5) / SIZE.w, y: 0.6 + (F * y) / (z + 1.5) / SIZE.h, z: 0, visibility: 1 }), mark = ([x, y, z]) => ({ x, y, z, visibility: 1 });
  const hand = Array.from({ length: 21 }, () => [0, 0, 0]);
  hand[9] = cam(unit(point)).map((c) => c * 0.09);
  hand[5] = add(hand[9], cam(palm), -0.03); hand[17] = add(hand[9], cam(palm), 0.04);
  return [{ worldLandmarks: [world.map(mark)], landmarks: [world.map(shot)] },
    { worldLandmarks: [hand.map(mark)], landmarks: [hand.map((p) => shot(add(world[16], p, 1)))] }];
}
function copied(...pose) {
  const copy = M.createCopier(arm), [body, hand] = person(...pose);
  let got = null;
  for (let i = 0; i < 40; i++) got = copy(body, hand, SIZE, i / 30) ?? got;
  return got;
}

test('no pulse widths: the metal arm can never become a command for real servos', () => {
  assert.ok(!/"us_|usb|firmware/i.test(JSON.stringify(M.CONFIG)));
  assert.throws(() => D.toPulses(arm.HOME, M.CONFIG));
  assert.throws(() => D.toPulses({ ...arm.HOME, base: 0 }, { ...D.CONFIG, joints: M.CONFIG.joints }), 'even with the kit\'s rod limits');
});

test('home and every layout are legal, and the grip point solver matches the forward kinematics', () => {
  assert.ok(arm.legal(arm.HOME));
  for (const [base, mm, height] of [[0, 230, 19], [40, 240, 68], [-70, 200, 90]]) {
    const q = arm.poseAt(base, mm, height), [x, y, z] = arm.gripPoint(q);
    near(Math.hypot(x, z), mm, 1e-6, 'radius');
    near(y, height, 1e-6, 'height');
    near((Math.atan2(-x, z) * 180) / Math.PI, base, 1e-6, 'base');
  }
  for (let seed = 1; seed <= 50; seed++) assert.equal(S.lost(S.createDesk(seed)), 0, `seed ${seed}`);
});

test('links keep their length, and the claw frame stays square, in any pose', () => {
  const r = W.rng(3), gap = (a, b) => Math.hypot(...a.map((v, i) => v - b[i])), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  for (let i = 0; i < 200; i++) {
    const q = Object.fromEntries(arm.joints.map((j) => [j.name, r.range(j.min_deg, j.max_deg)])), p = arm.points(q), f = arm.frame(q);
    near(gap(p.shoulder, p.elbow), M.CONFIG.arm.upper_mm, 1e-9, 'upper');
    near(gap(p.elbow, p.wrist), M.CONFIG.arm.fore_mm, 1e-9, 'fore');
    near(gap(p.wrist, p.grip), M.CONFIG.arm.grip_mm, 1e-9, 'hand');
    for (const [a, b, want] of [['ahead', 'ahead', 1], ['right', 'right', 1], ['up', 'up', 1], ['ahead', 'right', 0], ['ahead', 'up', 0], ['right', 'up', 0]]) near(dot(f[a], f[b]), want, 1e-9, a + b);
  }
});

test('follow: a pose within reach is copied exactly', () => {
  for (const [heading, upper, fore, hand, roll] of [[0, 20, 10, 0, 0], [-50, -20, 50, 20, 60], [80, 60, 0, -40, -80], [10, 0, 80, 60, 0]]) {
    const l = arm.lean(arm.follow({ heading, upper, fore, hand, roll }));
    for (const [k, want] of Object.entries({ base: heading, upper, fore, hand, roll })) near(l[k], want, 1e-9, k);
  }
});

test('follow: what the table stops is given up in order: hand, then upper link, then forearm', () => {
  const tilted = arm.lean(arm.follow(wish({ upper: 10, fore: -20, hand: -80 })));
  assert.deepStrictEqual([tilted.upper, Math.round(tilted.fore)], [10, -20]);
  assert.ok(tilted.hand > -80 && tilted.hand < 0);
  const hanging = arm.lean(arm.follow(wish({ upper: -75, fore: -35, hand: -60 })));
  near(hanging.fore, -35, 1e-6, 'forearm still yours');
  assert.ok(hanging.upper > -20 && hanging.upper < 0, `upper link as low as the table lets it: ${hanging.upper}`);
});

test('follow: always legal, and never jumps when you move smoothly', () => {
  const r = W.rng(11), pick = () => wish({ heading: r.range(-120, 120), upper: r.range(-90, 90), fore: r.range(-90, 90), hand: r.range(-90, 90), roll: r.range(-90, 90) });
  let held = 0, all = 0;
  for (let i = 0; i < 60; i++) {
    const from = pick(), to = pick();
    let last = null;
    for (let t = 0; t <= 1; t += 0.005) { // at most 1 degree per step in any part
      const q = arm.follow(Object.fromEntries(Object.keys(from).map((k) => [k, from[k] + t * (to[k] - from[k])])));
      all++;
      if (!q) { held++; last = null; continue; }
      assert.ok(arm.legal(q));
      if (last) for (const n of Object.keys(q)) assert.ok(Math.abs(q[n] - last[n]) < 12, `${n} jumped ${last[n]} -> ${q[n]}`);
      last = q;
    }
  }
  assert.ok(held / all < 0.02, `${held} of ${all} poses had no answer`);
});

test('follow: an arm on a higher stand that can hang down goes round its own base instead of freezing', () => {
  const joints = M.CONFIG.joints.map((j) => (j.name === 'shoulder' ? { ...j, min_deg: -80 } : j)), tall = M.createArm({ ...M.CONFIG, joints, arm: { ...M.CONFIG.arm, pivot_mm: 200 } });
  let last = null;
  for (let upper = 0; upper >= -90; upper -= 0.25) {
    const q = tall.follow(wish({ upper, fore: -60 }));
    assert.ok(q && tall.legal(q), `upper ${upper}`);
    if (last) for (const n of Object.keys(q)) assert.ok(Math.abs(q[n] - last[n]) < 3, `${n} at ${upper}: ${last[n]} -> ${q[n]}`);
    last = q;
  }
});

test('copy: your directions reach the robot with the right signs', () => {
  const right = copied([1, 0, 1], [1, 0.3, 1]);
  near(right.angles.base, 45, 12, 'arm out to the right turns the base right'); // createBody trusts one camera's depth only partly
  const left = copied([-0.3, 0, 1], [-0.6, 0, 1]);
  assert.ok(left.angles.base < -15, `${left.angles.base}`);
  const up = arm.lean(copied([0.2, -0.3, 1], [0, 1, 0.4]).angles);
  near(up.upper, -16, 8, 'upper');
  assert.ok(up.fore > 50, `forearm up: ${up.fore}`);
});

test('copy: the hand turns and tilts the wrist, and losing it holds the wrist', () => {
  const pose = [[0.3, 0, 1], [0, 0, 1]];
  near(copied(...pose).wish.roll, 0, 8, 'palm down');
  near(copied(...pose, { palm: [0, -1, 0] }).wish.roll, -90, 12, 'thumb up');
  const [body, up] = person(...pose, { point: [0, 0.7, 1] }), copy = M.createCopier(arm);
  let got;
  for (let i = 0; i < 40; i++) got = copy(body, up, SIZE, i / 30) ?? got;
  near(got.wish.hand, 35, 8, 'hand up');
  const before = got.wish.hand;
  for (let i = 40; i < 60; i++) got = copy(body, null, SIZE, i / 30);
  assert.equal(got.wish.hand, before);
});

test('wrist: half a turn looks the same to the jaws, and a hanging arm does not spin the base', () => {
  const across = (deg) => [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180), 0];
  near(M.wristFrom([0, 0, 1], across(100), 0, 85).roll, 100, 1e-6, 'nearest to where it was');
  near(M.wristFrom([0, 0, 1], across(170), 0, 0).roll, -10, 1e-6, 'not all the way round');
  assert.equal(M.wishFrom([0.05, -1, 0.05], [0, -1, 0.1], { heading: 33 }).heading, 33);
});

test('servos: led at a calm pace well under the datasheet speed, slower lifting, and weight adds up along a serial arm', () => {
  const desk = S.createDesk(1), target = { ...arm.HOME, base: 80 };
  let fastest = 0, last = 0;
  for (let i = 0; i < 2 * SECOND; i++) { S.step(desk, target); fastest = Math.max(fastest, (desk.q.base - last) * SECOND); last = desk.q.base; }
  near(desk.q.base, 80, 0.5, 'arrives');
  near(fastest, M.CONFIG.link_deg_s, 2, 'the chosen pace');
  near(arm.servo.base.speed, 60 / 0.17, 1e-9, 'the servo itself is still the datasheet one');
  const level = { ...arm.HOME, shoulder: 0, elbow: 0, wrist_pitch: 0 }, load = arm.weightLoad(level);
  assert.ok(load.shoulder > load.elbow && load.elbow > load.wrist_pitch && load.shoulder < 1, JSON.stringify(load));
  // torque = d(potential energy)/d(angle), the claw's mass alone
  const heavier = arm.weightLoad(level, 100).shoulder - load.shoulder, k = M.CONFIG.arm;
  near(heavier, (0.1 * 9.81 * (k.upper_mm + k.fore_mm + k.grip_mm)) / 1000 / (9.4 * 0.0981), 1e-6, '100 g at the grip');
});

test('whatever is commanded, every simulated pose is legal', () => {
  const r = W.rng(5), desk = S.createDesk(3);
  for (let i = 0; i < 40; i++) {
    const command = Object.fromEntries(arm.joints.map((j) => [j.name, r.range(j.min_deg - 20, j.max_deg + 20)]));
    for (let k = 0; k < 40; k++) { S.step(desk, command); assert.ok(arm.legal(desk.q), JSON.stringify(desk.q)); }
  }
});

function sortAll(own, sim, seed) { // point roughly at each cube, then at its bin
  const desk = sim.createDesk(seed), toward = (o, height, off) => { const p = polar(o); return { ...own.poseAt(p.deg + off, p.mm, height, 30), gripper: 45 }; };
  for (const cube of [...desk.world.cubes]) {
    for (const command of [toward(cube, 60, 4), toward(W.binFor(desk.world, cube.color), 80, -4)]) {
      for (let i = 0; i < 6 * SECOND; i++) { sim.step(desk, sim.assist(desk, command)); assert.ok(own.legal(desk.q)); }
    }
  }
  return sim.sorted(desk);
}

test('grab assist sorts the cubes', () => {
  for (const seed of [1, 2, 3]) assert.equal(sortAll(arm, S, seed), 3, `seed ${seed}`);
});

test('grab assist sorts from copied poses: arm hanging, hand low, only roughly in the right direction', () => {
  for (const seed of [1, 2, 3]) {
    const desk = S.createDesk(seed), point = (o, off) => ({ ...arm.follow(wish({ heading: polar(o).deg + off, upper: -73, fore: -35, hand: -20 })), gripper: 45 });
    for (const cube of [...desk.world.cubes]) {
      for (const command of [point(cube, 4), point(W.binFor(desk.world, cube.color), -4)]) for (let i = 0; i < 6 * SECOND; i++) S.step(desk, S.assist(desk, command));
    }
    assert.equal(S.sorted(desk), 3, `seed ${seed}`);
  }
});

test('grab assist leaves a copied pose alone until you are at a cube', () => {
  const desk = S.createDesk(1), away = { ...arm.follow(wish({ heading: 0, upper: 60, fore: 30 })), gripper: 45 };
  assert.equal(S.assist(desk, away), away);
});

test('joints can be left out of the list: no wrist still sorts, others still move', () => {
  const four = without('wrist_pitch', 'wrist_roll');
  assert.deepStrictEqual(Object.keys(four.HOME), ['base', 'shoulder', 'elbow', 'gripper']);
  assert.equal(sortAll(four, P.createSim(four), 1), 3);
  for (const names of [['wrist_roll'], ['wrist_pitch'], ['gripper'], ['base'], ['elbow', 'wrist_pitch', 'wrist_roll']]) {
    const own = without(...names), sim = P.createSim(own), desk = sim.createDesk(1), q = own.follow(wish({ upper: 40, fore: 20 }));
    assert.ok(q && own.legal(q), names.join());
    for (let i = 0; i < SECOND; i++) sim.step(desk, sim.assist(desk, { ...own.HOME, ...q }));
    assert.deepStrictEqual(Object.keys(desk.q), own.joints.map((j) => j.name));
    assert.ok(Object.values(desk.q).every(Number.isFinite), names.join());
  }
});

test('position control covers the whole range and moves without jumps', () => {
  for (const side of [-1, 0, 1]) for (const reach of [0, 0.5, 1]) {
    let last = -Infinity;
    for (let up = -1; up <= 1.001; up += 0.05) {
      const q = arm.toPosition([side, up, reach]);
      assert.ok(q && arm.legal(q), `${side} ${up} ${reach}`);
      const height = arm.gripPoint(q)[1];
      assert.ok(height > last, `${height}`);
      last = height;
      assert.equal(q.base, side * 90);
    }
  }
});

test('the 3D model puts the grip point where the maths does, for every set of joints, and only turns its parts', async () => {
  const THREE = await import('three'), { createMetalArm } = await import('../web/ui/desk-arm-metal-model.js');
  for (const own of [arm, without('wrist_pitch', 'wrist_roll'), without('wrist_roll'), without('base', 'gripper')]) {
    const model = createMetalArm(THREE, own), r = W.rng(2), meshes = [];
    model.group.traverse((o) => { if (o.isMesh) meshes.push(o); });
    assert.ok(meshes.length < 100, `${meshes.length} meshes`);
    for (const m of meshes) assert.ok(m.castShadow && m.receiveShadow && !m.geometry.attributes.position.array.some(Number.isNaN));
    for (let i = 0; i < 10; i++) {
      const q = Object.fromEntries(own.joints.map((j) => [j.name, r.range(j.min_deg, j.max_deg)]));
      model.setPose(q);
      model.group.updateMatrixWorld(true);
      // the middle between the two rubber faces, whose own origin is the middle of each pad
      const jaws = model.jaws.map((j) => j.getWorldPosition(new THREE.Vector3())), middle = jaws[0].clone().add(jaws[1]).multiplyScalar(500);
      const { gripper } = own.lean(q), want = own.place(q, [M.CONFIG.arm.grip_mm + own.jaw(gripper).ahead, 0, 0]);
      middle.toArray().forEach((v, k) => near(v, want[k], 1e-6, 'xyz'[k]));
      near(jaws[0].distanceTo(jaws[1]) * 1000, 2 * own.jaw(gripper).out, 1e-6, 'gap');
      const right = own.place(q, [M.CONFIG.arm.grip_mm + own.jaw(gripper).ahead, own.jaw(gripper).out, 0]);
      jaws[0].toArray().forEach((v, k) => near(v * 1000, right[k], 1e-6, 'right jaw'));
    }
  }
});

test('motion: a jittery command is followed within the speed and acceleration limits, and joints arrive together', () => {
  const r = W.rng(8), desk = S.createDesk(1), far = { ...arm.HOME, base: 70, shoulder: 100, elbow: -40 };
  desk.world.cubes = [];
  desk.world.bins = [];
  let q = { ...desk.q }, speed = {}, peak = 0, jolt = 0;
  for (let i = 0; i < 6 * SECOND; i++) {
    const to = Math.floor(i / SECOND) % 2 ? arm.HOME : far;
    S.step(desk, Object.fromEntries(Object.entries(to).map(([n, v]) => [n, v + r.range(-3, 3)])));
    for (const n of Object.keys(q)) {
      const v = (desk.q[n] - q[n]) * SECOND;
      peak = Math.max(peak, Math.abs(v));
      jolt = Math.max(jolt, Math.abs(v - (speed[n] ?? 0)) * SECOND);
      speed[n] = v;
    }
    q = { ...desk.q };
  }
  assert.ok(peak < M.CONFIG.link_deg_s + 2, `${peak} deg/s`);
  assert.ok(jolt < 450, `${jolt} deg/s2`); // the setpoint asks for 300; the servo's own spring adds a little

  const still = S.createDesk(1), done = {};
  still.world.cubes = [];
  still.world.bins = [];
  for (let i = 1; i <= 3 * SECOND; i++) {
    S.step(still, far);
    for (const n of ['base', 'shoulder', 'elbow']) if (!done[n] && Math.abs(still.q[n] - far[n]) < 1) done[n] = i / SECOND;
  }
  const times = Object.values(done);
  assert.ok(times.length === 3 && Math.max(...times) - Math.min(...times) < 0.25, JSON.stringify(done));
});

// a hand resting just beside a cube, then anywhere else
const beside = (cube, off = 0) => ({ ...arm.poseAt(polar(cube).deg + off, polar(cube).mm, 60, 30), gripper: 45 });

test('grab assist keeps its cube when your hand drifts on the way down, and a clear move away cancels', () => {
  for (const [drift, takes] of [[17, true], [28, true], [55, false]]) { // degrees; about 70 mm, 110 mm (beyond keep, inside cancel) and 220 mm
    const desk = S.createDesk(1), cube = desk.world.cubes[0], off = polar(cube).deg > 0 ? 1 : -1;
    for (let i = 0; i < 6 * SECOND && !desk.aim?.down; i++) S.step(desk, S.assist(desk, beside(cube)));
    assert.ok(desk.aim.down, 'it is on the way down');
    let highest = 0;
    for (let i = 0; i < 6 * SECOND; i++) { // it may already have carried the cube on to a bin by the end
      S.step(desk, S.assist(desk, beside(cube, off * drift)));
      if (desk.held?.cube === cube) highest = Math.max(highest, S.toMetres(cube.pos)[1] * 1000);
    }
    assert.equal(highest > 50, takes, `drift ${drift}: lifted to ${highest} mm`);
  }
});

test('grab assist ignores a hand that only sweeps past', () => {
  const desk = S.createDesk(1), cube = desk.world.cubes[0];
  for (let i = 0; i < 2 * SECOND; i++) { // 80 degrees in 2 s, about 160 mm/s, straight across the cube
    S.step(desk, S.assist(desk, beside(cube, -40 + (40 * i) / SECOND)));
    assert.equal(desk.aim.cube, null);
  }
  assert.equal(desk.held, null);
});
