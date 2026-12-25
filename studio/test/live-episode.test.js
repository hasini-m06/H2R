// A finished live run -> task, layout, gates, episode. Runs are built by hand; real clips are checked outside the repo.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'raster', 'human-demo', 'lift3d', 'live3d', 'h2r', 'live-episode']) require(`../web/core/${f}.js`);
const CR = globalThis.CR, LE = CR.liveEpisode, H = CR.h2r;

const cam = CR.raster.lookAt({ x: 0, y: 1.5, z: 0.55 }, { x: 0, y: 0.75, z: 0 }, 300, 320, 240), SHEET = [0.297, 0.21];
const cal = (off = 0) => CR.live3d.calibrate([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b], i) => { const p = cam.project({ x: (a * SHEET[0]) / 2, y: 0.75, z: (b * SHEET[1]) / 2 }); return [p[0] + (i === 0 ? off : 0), p[1]]; }), SHEET, 320, 240);
const START = { red: [0.1, -0.12], blue: [-0.14, -0.1], yellow: [0, -0.13] }, ZONES = { red: [-0.16, 0.1], blue: [0, 0.12], yellow: [0.16, 0.1] };

// turn: the same scene seen after walking round the table by that many radians
function run({ order = ['yellow', 'red', 'blue'], turn = 0, change = () => {}, ...rest } = {}) {
  const at = ([x, z]) => ({ x: x * Math.cos(turn) - z * Math.sin(turn), z: x * Math.sin(turn) + z * Math.cos(turn) });
  const tracker = { cal: cal(), zones: {}, cubes: {}, events: [] };
  for (const c of LE.COLORS) [tracker.zones[c], tracker.cubes[c]] = [at(ZONES[c]), { state: 'placed' }];
  order.forEach((color, i) => tracker.events.push({ t: 1 + 3 * i, type: 'grasp', color, ...at(START[color]) }, { t: 3 + 3 * i, type: 'place', color, ...at(ZONES[color]) }));
  change(tracker);
  return LE.build({ name: 'test', tracker, cameraMoved: false, times: Array.from({ length: 200 }, (_, i) => i / 15), rect: SHEET, sizes: CR.live3d.DEFAULTS, ...rest });
}

test('a good run is accepted, keeps its order and layout, and the robot sorts it', () => {
  const e = run();
  assert.equal(e.accepted, true, e.reasons.join());
  assert.deepEqual(e.order, ['yellow', 'red', 'blue']);
  assert.deepEqual(e.layout.bins.map(([c]) => c), ['red', 'blue', 'yellow']); // facing the camera, image-left is the demonstrator's right = -x
  assert.deepEqual([...new Set(e.events.filter((v) => v.type === 'grasp').map((v) => v.color))], e.order);
  assert.deepEqual(e.lineage.source_frames.map(Number.isInteger), [true, true]);
  assert.equal(e.synthetic, true, 'the rows are simulated');
  assert.equal(e.source_video, 'real');
  assert.match(e.robot_motion, /not copied from the hand/);
});

test('the task does not depend on which side of the table the camera stands', () => {
  const a = run().task, b = run({ turn: Math.PI }).task, c = run({ turn: 1.1 }).task;
  for (const o of [b, c]) for (const k of ['cubes', 'targets']) for (const color of LE.COLORS) for (const i of [0, 1]) assert.ok(Math.abs(a[k][color][i] - o[k][color][i]) < 2e-4, `${k} ${color}`);
});

test('the layout matches to_seed() of framework/perception/video_task.py on one of its own clips (Top_5)', () => {
  const l = LE.toLayout({ cubes: { red: [0.2141, -0.0172], blue: [-0.1679, -0.1269], yellow: [-0.0462, -0.0966] }, targets: { red: [0.0542, 0.0986], blue: [0.1712, 0.1245], yellow: [-0.2254, 0.0176] }, pick_order: ['blue', 'red', 'yellow'] });
  assert.deepEqual(l.cubes, [['blue', -0.1412, 0.19], ['yellow', -0.0388, 0.2086], ['red', 0.18, 0.26]]);
  assert.deepEqual(l.bins, [['yellow', -0.16, 0.37], ['red', 0, 0.37], ['blue', 0.16, 0.37]]);
  assert.equal(l.bins_order_ambiguous, false);
  assert.ok(l.changed.x_scale < 1 && l.changed.moved_m.red[0] < 0, 'what was squeezed is recorded');
});

test('bad runs are refused with a reason, before the robot moves', () => {
  const cases = [
    ['LOW_CONFIDENCE', { cameraMoved: true }],
    ['LOW_CONFIDENCE', { change: (t) => { delete t.zones.red; } }],
    ['LOW_CONFIDENCE', { change: (t) => { delete t.cubes.red; } }],
    ['LOW_CONFIDENCE', { change: (t) => { t.events.find((e) => e.type === 'place' && e.color === 'red').t = 9.1; } }], // with blue's
    ['LOW_CONFIDENCE', { change: (t) => { for (const e of t.events) if (e.type === 'grasp') Object.assign(e, t.zones[e.color]); } }],
    ['LOW_CONFIDENCE', { change: (t) => { t.cal = cal(14); } }],
    ['OCCLUSION', { change: (t) => { t.events[2].inferred = true; } }],
    ['DROP', { change: (t) => { t.cubes.blue.state = 'rest'; } }],
    ['DROP', { change: (t) => { const at = t.zones.red; t.events.push({ t: 20, type: 'grasp', color: 'red', ...at }, { t: 22, type: 'place', color: 'red', ...at }); } }], // lifted off its zone and put back
    ['DROP', { change: (t) => { t.cubes.blue.state = 'carried'; } }],
  ];
  cases.forEach(([code, change], i) => {
    const e = run(change);
    assert.equal(e.accepted, false, `case ${i}`);
    assert.ok(e.reasons.includes(code), `case ${i}: ${e.reasons}`);
    assert.ok(e.gates.perception.details.length && !e.rows, `case ${i}`);
  });
  assert.deepEqual(run({ times: [0, 2, 1, 3, 12] }).reasons, ['INVALID_SCHEMA'], 'time going backwards');
});

test('live episodes are packaged like the other datasets, with refused runs listed', () => {
  const ds = H.packageEpisodes([run(), run({ cameraMoved: true })], 'live_video');
  assert.equal(ds.meta.info.total_episodes, 1);
  assert.equal(ds.meta.info.synthetic, true);
  assert.deepEqual(ds.meta.rejected, [{ clip_id: 'test', reasons: ['LOW_CONFIDENCE'] }]);
  assert.ok(ds.episodes[0].rows.every((r) => r['observation.state'].length === 8 && r.action.length === 43 && r.episode_index === 0));
});
