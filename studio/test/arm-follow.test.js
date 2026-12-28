const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { armFollow: F, realArm: R } = { ...require('../web/core/arm-follow.js'), ...require('../web/core/real-arm.js') };

// your hand at (right, up) from your shoulder, in arm lengths; the elbow lies on the way
function person(right, up) {
  const p = (x, y, z = 0) => ({ x, y, z, visibility: 1 });
  const image = Array.from({ length: 33 }, () => p(0.5, 0.5)), world = Array.from({ length: 33 }, () => p(0, 0));
  world[16] = p(-right, -up);
  world[14] = p(0, 0, -Math.sqrt(Math.max(0, 0.25 - (right * right + up * up) / 4))); // both arm halves 0.5 long
  world[14].x = -right / 2; world[14].y = -up / 2;
  return { landmarks: [image], worldLandmarks: [world] };
}

test('the hand is read from the shoulder: right, left, up, down; an unseen arm is null', () => {
  const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} ${b}`);
  for (const [x, y] of [[0.8, 0], [-0.8, 0], [0, 0.6], [0.3, -0.7]]) { const { hand } = F.read(person(x, y), null); near(hand.x, x); near(hand.y, y); }
  assert.strictEqual(F.read({ landmarks: [], worldLandmarks: [] }, null), null);
  const hidden = person(0, 0); hidden.landmarks[0][16].visibility = 0.1;
  assert.strictEqual(F.read(hidden, null), null);
});

test('the neutral button moves straight ahead to where your hand is', () => {
  const follow = F.createFollower();
  assert.strictEqual(follow.setNeutral(), false);
  follow(person(0.3, 0), null, 0);
  assert.strictEqual(follow.setNeutral(), true);
  assert.ok(Math.abs(follow(person(0.3, 0), null, 2).hand.x) < 1e-6);
});

test('stable tracking rejects low-visibility arm joints and uncertain hand classifications', () => {
  const hiddenElbow = person(0.2, 0.1); hiddenElbow.landmarks[0][14].visibility = 0.3;
  assert.strictEqual(F.read(hiddenElbow, null), null);
  const pose = person(0.2, 0.1), wrist = pose.landmarks[0][16];
  const handPoints = Array.from({ length: 21 }, () => ({ x: wrist.x, y: wrist.y, z: 0 }));
  const hand = { landmarks: [handPoints], worldLandmarks: [handPoints], handedness: [[{ score: 0.2 }]] };
  assert.strictEqual(F.read(pose, hand).closed, false);
  hand.handedness[0][0].score = 0.9;
  assert.ok(F.read(pose, hand));
});

test('One Euro output reduces stationary jitter and follows gradual fast motion', () => {
  const raw = F.createFollower({ stable: false }), stable = F.createFollower({ stable: true });
  let rawValues = [], stableValues = [];
  for (let i = 0; i < 90; i++) {
    const noise = ((i * 37) % 13 - 6) * 0.008;
    const pose = person(noise, 0.2);
    rawValues.push(raw(pose, null, i / 30).hand.x);
    stableValues.push(stable(pose, null, i / 30).hand.x);
  }
  const variance = (values) => { const mean = values.reduce((a, b) => a + b, 0) / values.length; return values.reduce((s, x) => s + (x - mean) ** 2, 0) / values.length; };
  assert.ok(variance(stableValues.slice(10)) < variance(rawValues.slice(10)) * 0.6);
  let followed;
  for (let i = 90; i < 120; i++) followed = stable(person(0.03 + (i - 90) * 0.025, 0.2), null, i / 30);
  assert.ok(followed && followed.hand.x > 0.55);
});

test('stable tracking follows slow arm movement without freezing', () => {
  const stable = F.createFollower();
  let last;
  for (let i = 0; i < 90; i++) last = stable(person(i * 0.004, 0.2), null, i / 30);
  assert.ok(last && last.hand.x > 0.2 && last.hand.x < 0.36);
});

test('stable tracking drops a one-frame jump and returns null while landmarks are lost', () => {
  const follow = F.createFollower();
  assert.ok(follow(person(0, 0.2), null, 0));
  assert.strictEqual(follow(person(1, 0.2), null, 1 / 30), null);
  assert.strictEqual(follow(null, null, 2 / 30), null);
  assert.ok(follow(person(0.02, 0.2), null, 3 / 30));
});

// where the claw really ends up for these joint angles
function clawAt(q) {
  let angle = 0, out = 0, y = F.SHOULDER_Y;
  [q.shoulder, q.elbow, q.wrist].forEach((turn, i) => { angle += turn; out += F.LINKS[i] * Math.sin(angle); y += F.LINKS[i] * Math.cos(angle); });
  return { x: out * Math.sin(q.yaw), y, z: out * Math.cos(q.yaw) };
}

test('the simulated claw goes where the hand goes, never into the table, elbow on top', () => {
  const claw = (x, y, z = 0.3) => clawAt(F.solve(F.clawTarget({ x, y, z })));
  for (let x = -1; x <= 1; x += 0.1) for (let y = -1; y <= 1; y += 0.1) for (const z of [-0.5, 0, 0.5, 1]) assert.ok(claw(x, y, z).y > 0.3, `${x} ${y} ${z}`);
  for (const y of [-0.5, 0, 0.3]) for (let x = -0.8; x < 0.75; x += 0.1) assert.ok(claw(x + 0.1, y).x > claw(x, y).x, `right ${x} ${y}`);
  for (const x of [-0.6, 0, 0.6]) for (let y = -0.55; y < 0.4; y += 0.1) assert.ok(claw(x, y + 0.1).y > claw(x, y).y, `up ${x} ${y}`);
  const low = F.solve(F.clawTarget({ x: 0, y: -0.6, z: 0 }));
  assert.ok(low.elbow > 1.5 && Math.abs(low.shoulder) < 0.8);
});

const POSES = { centre: [1800], straight: [1500, 1500, 1500], rest: [1600, 700, 700], open: [1400], closed: [1600] };
const HANDS = [];
for (let x = -1; x <= 1; x += 0.25) for (let y = -1; y <= 1; y += 0.25) for (const z of [0, 0.5, 1]) HANDS.push({ x, y, z });
const goal = (hand, t = POSES) => R.pulses(t, { hand, closed: false });

// shoulder load as a share of 8.5 kg.cm, the weakest servo it could have; masses from hardware/metal_arm/sim/params.py
function shoulderLoad([, s, e, w]) {
  const x1 = 1.05 * Math.sin(s), x2 = x1 + 0.95 * Math.sin(s + e), hand = Math.sin(s + e + w);
  const cm = 10 * (0.045 * x1 / 2 + 0.07 * x1 + 0.03 * (x1 + x2) / 2 + 0.07 * x2 + 0.055 * (x2 + 0.435 * hand) + 0.045 * (x2 + 1.05 * hand));
  return Math.abs(cm) / 8.5;
}

test('every hand position gives the real arm a safe pose: table, servo range, cable, shoulder load', () => {
  let load = 0;
  for (const hand of HANDS) {
    const us = goal(hand), angles = R.toAngles(POSES, us);
    assert.ok(R.lowest(angles) > R.LOWEST, JSON.stringify(hand));
    us.forEach((v, ch) => assert.ok(v >= R.area(POSES)[ch][0] && v <= R.area(POSES)[ch][1], `${ch} ${v}`));
    load = Math.max(load, shoulderLoad(angles));
  }
  assert.ok(load < 0.6, `load ${load}`);
});

test('the real arm turns and rises the way your hand does; the base can be flipped', () => {
  assert.ok(goal({ x: 0.6, y: 0, z: 0 })[0] < 1800 && goal({ x: -0.6, y: 0, z: 0 })[0] > 1800);
  assert.ok(goal({ x: 0.6, y: 0, z: 0 }, { ...POSES, flipBase: true })[0] > 1800);
  const tip = (y) => { let a = 0, h = F.SHOULDER_Y; R.toAngles(POSES, goal({ x: 0, y, z: 0.3 })).slice(1).forEach((q, i) => { a += q; h += F.LINKS[i] * Math.cos(a); }); return h; };
  for (let y = -0.3; y < 0.5; y += 0.1) assert.ok(tip(y + 0.1) > tip(y), `${y}`);
});

test('moving between any two poses stays off the table, within speed, and arrives', () => {
  const poses = [R.home(POSES), ...HANDS.filter((_, i) => i % 9 === 0).map((h) => goal(h))];
  for (const speed of Object.values(R.SPEEDS)) for (const from of poses) for (const to of poses) {
    let at = from, n = 0;
    const floor = Math.min(R.LOWEST, R.lowest(R.toAngles(POSES, from))) - 1e-6;
    for (; n < 400 && at.some((v, ch) => Math.abs(v - to[ch]) > 0.5); n++) {
      const next = R.step(POSES, at, to, speed, 0.1);
      next.forEach((v, ch) => assert.ok(Math.abs(v - at[ch]) <= speed[ch] * 0.1 + 1e-6));
      assert.ok(R.lowest(R.toAngles(POSES, next)) >= floor, `${from} -> ${to}`);
      at = next;
    }
    assert.ok(n < 400, `stuck ${from} -> ${to}`);
  }
});

test('the link wakes one joint at a time, follows slowly, folds and switches off', async () => {
  const sent = [];
  let feed, t = 0;
  const readable = new ReadableStream({ start(c) { feed = (s) => c.enqueue(new TextEncoder().encode(s)); } });
  const writable = new WritableStream({ write(chunk) { const l = new TextDecoder().decode(chunk).trim(); sent.push(l); if (l === '?') feed('ready 0 0 0 0 0\n'); } });
  const arm = await R.connect({ open: async () => {}, close: async () => {}, readable, writable }, { onStop: () => {}, now: () => t });
  const run = async (ms, cmd) => { for (let i = 0; i < ms / 100; i++) { t += 100; if (cmd) arm.wish(cmd); arm.tick(); } await new Promise((r) => setTimeout(r, 5)); };
  const moves = () => sent.filter((l) => l.startsWith('g'));
  assert.ok(arm.follow(POSES));
  await run(1000);
  assert.deepStrictEqual(moves(), ['g 1 1600']);
  await run(6000);
  await run(20000, { hand: { x: 0.8, y: 0.2, z: 0.3 }, closed: true });
  assert.deepStrictEqual(arm.at.map(Math.round), R.pulses(POSES, { hand: { x: 0.8, y: 0.2, z: 0.3 }, closed: true }));
  arm.fold();
  while (arm.at.some((us, ch) => us !== null && Math.abs(us - R.home(POSES)[ch]) >= 0.5)) await run(100);
  assert.ok(!sent.includes('x')); // arrived, still powered
  await run(2000);
  assert.strictEqual(sent.filter((l) => l !== 'k').at(-1), 'x');
  await arm.close();
});

test('a joint outside its limits is walked back slowly, not driven by the firmware', async () => {
  const sent = [];
  let feed, t = 0;
  const readable = new ReadableStream({ start(c) { feed = (s) => c.enqueue(new TextEncoder().encode(s)); } });
  const writable = new WritableStream({ write(chunk) { const l = new TextDecoder().decode(chunk).trim(); sent.push(l); if (l === '?') feed('ready 0 0 0 0 0\n'); } });
  const arm = await R.connect({ open: async () => {}, close: async () => {}, readable, writable }, { onStop: () => {}, now: () => t });
  arm.jog(0, 0, 2450);
  arm.follow(POSES);
  await new Promise((r) => setTimeout(r, 5));
  assert.ok(sent.includes('L 0 1300 2450'));
  await arm.close();
});

test('pause stays paused, fold never drops a half-powered arm, a restart frees the port', async () => {
  const sent = [];
  let feed, t = 0, closed = 0, stopped = '';
  const readable = new ReadableStream({ start(c) { feed = (s) => c.enqueue(new TextEncoder().encode(s)); } });
  const writable = new WritableStream({ write(chunk) { const l = new TextDecoder().decode(chunk).trim(); sent.push(l); if (l === '?') feed('ready 0 0 0 0 0\n'); } });
  const arm = await R.connect({ open: async () => {}, close: async () => { closed++; }, readable, writable }, { onStop: (m) => { stopped = m; }, now: () => t });
  const run = async (ms, cmd) => { for (let i = 0; i < ms / 100; i++) { t += 100; if (cmd) arm.wish(cmd); arm.tick(); } await new Promise((r) => setTimeout(r, 5)); };
  arm.follow(POSES);
  await run(1000);
  assert.strictEqual(arm.fold(), false); // only the shoulder is powered
  assert.ok(!sent.includes('x'));
  await run(7000);
  arm.hold();
  const before = [...arm.at];
  await run(3000, { hand: { x: 0.8, y: 0.2, z: 0.3 }, closed: true });
  assert.deepStrictEqual(arm.at, before);
  arm.follow(POSES);
  await run(1000, { hand: { x: 0.8, y: 0.2, z: 0.3 }, closed: true });
  assert.notDeepStrictEqual(arm.at, before);
  feed('BOOT\n');
  await new Promise((r) => setTimeout(r, 20));
  assert.match(stopped, /restarted/);
  assert.strictEqual(closed, 1);
});

// a fake arm: answers ? with these pulses
async function fake(report = 'ready 0 0 0 0 0') {
  const s = { sent: [], t: 0, stopped: '' };
  const readable = new ReadableStream({ start(c) { s.feed = (l) => c.enqueue(new TextEncoder().encode(l + '\n')); } });
  const writable = new WritableStream({ write(chunk) { const l = new TextDecoder().decode(chunk).trim(); s.sent.push(l); if (l === '?') s.feed(report); } });
  s.settle = () => new Promise((r) => setTimeout(r, 5));
  s.run = async (ms, cmd) => { for (let i = 0; i < ms / 100; i++) { s.t += 100; if (cmd) s.arm.wish(cmd); s.arm.tick(); } await s.settle(); };
  s.moves = (ch) => s.sent.filter((l) => l.startsWith(`g ${ch}`)).map((l) => Number(l.split(' ')[2]));
  s.arm = await R.connect({ open: async () => {}, close: async () => {}, readable, writable }, { onStop: (m) => { s.stopped = m; }, now: () => s.t });
  return s;
}
const FAR = { hand: { x: 0.8, y: 0.2, z: 0.3 }, closed: false };

test('reconnecting to joints that are still powered moves them slowly from where they are', async () => {
  const s = await fake('ready 2200 1600 700 700 1400');
  assert.deepStrictEqual(s.arm.at, [2200, 1600, 700, 700, 1400]);
  s.arm.follow(POSES);
  await s.run(1000, FAR);
  assert.ok(s.moves(0)[0] >= 2190, `${s.moves(0)[0]}`);
  await s.arm.close();
});

test('older firmware, which cannot say where the joints are, is refused', async () => {
  await assert.rejects(fake('ready'), /older firmware/);
});

test('when your arm, the camera or the tracker is lost, the arm stops within half a second', async () => {
  const s = await fake();
  s.arm.follow(POSES);
  await s.run(8000);
  await s.run(500, FAR);
  await s.run(600);
  const at = [...s.arm.at];
  assert.notDeepStrictEqual(at.map(Math.round), R.pulses(POSES, FAR));
  await s.run(5000);
  assert.deepStrictEqual(s.arm.at, at);
  await s.arm.close();
});

test('fold ends a pause, so Space means stop again', async () => {
  const s = await fake('ready 1800 1600 700 700 1400');
  s.arm.follow(POSES);
  s.arm.hold();
  assert.strictEqual(s.arm.paused, true);
  s.arm.fold();
  assert.strictEqual(s.arm.paused, false);
  await s.arm.close();
});

test('after servos off the base wakes where it was, then turns slowly', async () => {
  const s = await fake();
  s.arm.jog(0, 0, 1300, 1800);
  s.arm.off();
  await s.settle();
  s.sent.length = 0;
  s.arm.follow(POSES);
  await s.run(8000);
  const base = s.moves(0);
  assert.strictEqual(base[0], 1300);
  base.slice(1).forEach((us, i) => assert.ok(Math.abs(us - base[i]) <= 11, `${base[i]} -> ${us}`));
  await s.arm.close();
});

test('the base buttons stop at the cable limit once straight ahead is saved', async () => {
  const s = await fake();
  s.arm.jog(0, 0, 1800, 1800);
  for (let i = 0; i < 30; i++) s.arm.jog(0, 50, 1800, 1800);
  assert.strictEqual(s.arm.at[0], 2300);
  await s.arm.close();
});

test('a servo board that is gone after a restart stops the link', async () => {
  const s = await fake();
  s.feed('no PCA9685 at 0x40: check SDA 21 / SCL 22');
  await new Promise((r) => setTimeout(r, 20));
  assert.match(s.stopped, /CUT SERVO POWER/);
});

test('the real arm is slower than the firmware it drives', (t) => {
  const firmware = path.join(__dirname, '../../hardware/metal_arm/esp_servo_cal/esp_servo_cal.ino');
  if (!fs.existsSync(firmware)) return t.skip('protected metal-arm firmware is not present in this checkout');
  const ino = fs.readFileSync(firmware, 'utf8');
  assert.ok(Math.max(...R.SPEEDS.fast) < Number(/STEP_US = ([\d.]+)/.exec(ino)[1]) * 50);
});
