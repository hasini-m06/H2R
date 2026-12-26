// Live-interaction disturbances: the robot must recover from state, not from a script.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'interact']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const { createEpisode, stepEpisode } = CR.runner;
const SEED = 1847;

const stepUntil = (ep, pred, limit = 4000) => {
  for (let i = 0; i < limit && !ep.done && !pred(ep); i++) stepEpisode(ep);
};
const finish = (ep) => stepUntil(ep, () => false, 12000);
const hasGrasp = (ep) => ep.events.some((e) => e.type === 'grasp');
const types = (ep) => ep.events.map((e) => e.type + (e.kind ? ':' + e.kind : ''));

test('bump the first grasp: disturbance is logged, the cube is re-grasped, episode succeeds', () => {
  const ep = createEpisode(SEED);
  stepUntil(ep, hasGrasp);
  const grasp = ep.events.find((e) => e.type === 'grasp');
  assert.equal(CR.interact.bumpGrasp(ep), true);
  finish(ep);
  assert.equal(ep.success, true, String(ep.failure));
  const di = ep.events.findIndex((e) => e.type === 'disturbance');
  assert.equal(ep.events[di].kind, 'bump');
  assert.ok(ep.events.slice(di).some((e) => e.type === 'grasp' && e.color === grasp.color), 're-grasp after bump');
});

test('bumpGrasp returns false when nothing is held', () => {
  const ep = createEpisode(SEED);
  assert.equal(CR.interact.bumpGrasp(ep), false);
  assert.ok(!ep.events.some((e) => e.type === 'disturbance'));
});

test('throw a sorted cube back after success: episode continues and succeeds again', () => {
  const ep = createEpisode(SEED);
  finish(ep);
  assert.equal(ep.success, true);
  const color = CR.world.COLORS.find((c) => CR.world.cubeInBin(ep.world, ep.world.cubes.find((x) => x.color === c)));
  const before = ep.events.length;
  assert.equal(CR.interact.throwBack(ep, color), true);
  assert.equal(ep.done, false);
  finish(ep);
  assert.equal(ep.success, true, String(ep.failure));
  const cube = ep.world.cubes.find((c) => c.color === color);
  assert.ok(CR.world.cubeInBin(ep.world, cube));
  assert.ok(ep.events.slice(before).some((e) => e.type === 'grasp' && e.color === color));
});

test('throwBack returns false when no cube is sorted', () => {
  assert.equal(CR.interact.throwBack(createEpisode(SEED)), false);
});

function dragScenario() {
  const ep = createEpisode(SEED);
  stepUntil(ep, (e) => e.events.some((v) => v.type === 'place'));
  const cube = ep.world.cubes.find((c) => !CR.world.cubeInBin(ep.world, c) && !c.heldBy);
  const from = { ...cube.pos };
  const to = { x: -from.x * 0.5 + 0.02, z: 0.3 };
  for (let i = 1; i <= 30; i++) {
    CR.interact.moveCube(ep, cube.color, { x: from.x + ((to.x - from.x) * i) / 30, z: from.z + ((to.z - from.z) * i) / 30 });
    stepEpisode(ep);
  }
  assert.equal(cube.heldBy, 'user');
  assert.equal(CR.interact.dropCube(ep, cube.color), true);
  finish(ep);
  return { ep, cube };
}

test('drag a not-yet-sorted cube to a new spot: robot still finishes', () => {
  const { ep, cube } = dragScenario();
  assert.equal(ep.success, true, String(ep.failure));
  assert.ok(ep.events.some((e) => e.type === 'disturbance' && e.kind === 'drag' && e.color === cube.color));
});

test('robot never grasps a user-held cube, and moveCube refuses a robot-held one', () => {
  const ep = createEpisode(SEED);
  stepUntil(ep, hasGrasp);
  const held = ep.world.cubes.find((c) => c.heldBy && c.heldBy !== 'user');
  const arm = held.heldBy;
  assert.equal(CR.interact.moveCube(ep, held.color, { x: 0, z: 0.3 }), false);
  assert.equal(held.heldBy, arm);
  const other = ep.world.cubes.find((c) => c !== held && !c.heldBy);
  assert.equal(CR.interact.moveCube(ep, other.color, { x: 0.3, z: 0.4 }), true);
  for (let i = 0; i < 600 && !ep.done; i++) {
    CR.interact.moveCube(ep, other.color, { x: 0.3, z: 0.4 });
    stepEpisode(ep);
    assert.equal(other.heldBy, 'user');
  }
  assert.ok(!ep.events.some((e) => e.type === 'grasp' && e.color === other.color));
});

test('same seed + same disturbance schedule gives identical event logs', () => {
  const run = () => {
    const ep = createEpisode(SEED);
    stepUntil(ep, hasGrasp);
    CR.interact.bumpGrasp(ep);
    finish(ep);
    CR.interact.throwBack(ep);
    finish(ep);
    return ep.events;
  };
  assert.deepEqual(run(), run());
  assert.ok(types({ events: run() }).includes('disturbance:throwBack'));
});

// Scoreboard: what the robot did, without what the judge did to it.
const run = (seed, options, disturbAt, disturb) => {
  const ep = createEpisode(seed, options);
  let pending = !!disturbAt;
  for (let i = 0; i < 12000 && !ep.done; i++) {
    stepEpisode(ep);
    if (pending && disturbAt(ep)) pending = (disturb(ep), false);
    CR.interact.score(ep);
  }
  return ep;
};
const count = (ep, type) => ep.events.filter((e) => e.type === type).length;

test('score: a clean episode sorts every cube with no drops, retries, falls or labels', () => {
  const s = CR.interact.score(run(SEED));
  assert.deepEqual([s.sorted, s.total, s.drops, s.retries, s.falls], [3, 3, 0, 0, null]);
  assert.ok(s.cubes.every((c) => c.label === null));
});

test('score: a bump the judge made is neither a robot drop nor a retry', () => {
  const ep = run(SEED, {}, hasGrasp, (e) => CR.interact.bumpGrasp(e));
  assert.ok(count(ep, 'grasp') > 3, 're-grasped');
  const s = CR.interact.score(ep);
  assert.deepEqual([s.drops, s.retries], [0, count(ep, 'miss')]);
});

test('score: drops after throwBack and drag are the judge\'s', () => {
  const ep = createEpisode(SEED);
  finish(ep);
  CR.interact.throwBack(ep);
  finish(ep);
  const dragged = dragScenario().ep;
  for (const e of [ep, dragged]) {
    assert.ok(count(e, 'drop') > 0, 'the settle logged a drop');
    assert.equal(CR.interact.score(e).drops, 0);
  }
});

test('score: the robot\'s own slip is a drop, and unsorted it is labelled "dropped"', () => {
  const ep = createEpisode(SEED);
  stepUntil(ep, (e) => e.events.some((v) => v.type === 'lift'));
  const cube = ep.world.cubes.find((c) => c.heldBy);
  CR.grasp.letGo(cube); // what checkSlip does, forced
  ep.pendingRelease.add(cube);
  ep.events.push({ t: 0, type: 'slip', color: cube.color });
  CR.interact.score(ep);
  ep.queue = [];
  cube.resting = true;
  ep.pendingRelease.delete(cube);
  ep.events.push({ t: 0, type: 'drop', color: cube.color });
  ep.done = true;
  const s = CR.interact.score(ep);
  assert.equal(s.drops, 1);
  assert.equal(s.cubes.find((c) => c.color === cube.color).label, 'dropped');
});

test('score: labels name the missed, wrong-bin and unfinished cubes, and clear when the episode reopens', () => {
  const missed = run(SEED, { graspTol: 0, maxTime: 8 });
  const target = missed.lastCall.meta.task.color, s = CR.interact.score(missed);
  assert.equal(s.retries, count(missed, 'miss') - 1);
  assert.deepEqual(s.cubes.map((c) => c.label), missed.plan.map((c) => (c === target ? 'missed grip' : 'unfinished')));
  const ep = createEpisode(SEED);
  const cube = ep.world.cubes[0], other = ep.world.bins.find((b) => b.color !== cube.color);
  cube.pos = { x: other.x, y: CR.world.TABLE.top + 0.033, z: other.z };
  ep.events.push({ t: 0, type: 'release', color: cube.color }, { t: 0, type: 'drop', color: cube.color });
  ep.done = true;
  const wrong = CR.interact.score(ep);
  assert.equal(wrong.drops, 0, 'wrong bin is not a drop');
  assert.equal(wrong.cubes.find((c) => c.color === cube.color).label, 'wrong bin');
  ep.done = false;
  assert.ok(CR.interact.score(ep).cubes.every((c) => c.label === null));
  const { LABELS } = require('../web/core/run-record.js').runRecord;
  for (const l of ['missed grip', 'wrong bin', 'unfinished', 'dropped']) assert.ok(LABELS.includes(l));
});

test('nudgeCube moves a free cube, the same way for the same seed, and the robot still finishes', () => {
  const go = () => {
    const ep = createEpisode(SEED);
    const before = ep.world.cubes.map((c) => ({ ...c.pos }));
    assert.equal(CR.interact.nudgeCube(ep), true);
    const moved = ep.world.cubes.filter((c, i) => Math.hypot(c.pos.x - before[i].x, c.pos.z - before[i].z) > 0.001);
    assert.equal(moved.length, 1);
    finish(ep);
    return ep;
  };
  const ep = go();
  assert.equal(ep.success, true, String(ep.failure));
  assert.equal(CR.interact.score(ep).drops, 0);
  assert.deepEqual(go().events, ep.events);
});

test('score: a cube the judge puts into its own bin is marked as the judge\'s, not the robot\'s', () => {
  const ep = createEpisode(SEED);
  const color = ep.plan[2], bin = CR.world.binFor(ep.world, color);
  CR.interact.moveCube(ep, color, bin);
  CR.interact.dropCube(ep, color);
  finish(ep);
  const s = CR.interact.score(ep);
  assert.equal(ep.success, true, String(ep.failure));
  assert.deepEqual(s.cubes.map((c) => c.byJudge), [false, false, true]);
});
