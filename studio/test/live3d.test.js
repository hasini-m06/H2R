// Live 2D -> 3D: scenes are drawn in the team's real paper colours with zones of the same colour as the cubes.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'raster', 'lift3d', 'live3d']) require(`../web/core/${f}.js`);
const CR = globalThis.CR, V = CR.live3d, R = CR.raster;

const SIZE = { w: 320, h: 240, f: 300 }, SHEET = [0.297, 0.21], TOP = CR.world.TABLE.top;
const RGB = { red: [205, 60, 75], blue: [95, 195, 225], yellow: [250, 205, 15], lime: [184, 245, 108] };
const ZONES = { red: [-0.16, 0.08], blue: [0, 0.08], yellow: [0.16, 0.08] };
const START = { red: [0.12, -0.1], blue: [-0.15, -0.1], yellow: [0, -0.12] };
const cam = R.lookAt({ x: 0, y: TOP + 0.75, z: 0.55 }, { x: 0, y: TOP, z: 0 }, SIZE.f, SIZE.w, SIZE.h);
const px = (x, z, h = 0) => cam.project({ x, y: TOP + h, z }).slice(0, 2);
const CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => px((a * SHEET[0]) / 2, (b * SHEET[1]) / 2));
const calib = () => V.calibrate(CORNERS, SHEET, SIZE.w, SIZE.h);

function draw(cubes, shift = [0, 0]) {
  const img = R.makeImage(SIZE.w, SIZE.h, [200, 200, 198]), move = (p) => [p[0] + shift[0], p[1] + shift[1]];
  for (const [c, [x, z]] of Object.entries(ZONES)) R.fillPoly(img, [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => move(px(x + a * 0.0525, z + b * 0.0525))), RGB[c]);
  for (const [c, p] of Object.entries(cubes).sort((a, b) => (a[1]?.[2] || 0) - (b[1]?.[2] || 0))) if (p) R.fillPoly(img, R.boxHull(cam, { x: p[0], y: TOP + p[2] + 0.025, z: p[1] }, 0.025, 0.025, 0.025, shift), RGB[c]);
  return img;
}

// Carry one cube at a time along an arc 15 cm high; the hand is simply not reported (the hardest case for height).
function* demo(order) {
  const at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]]));
  let t = 0;
  for (let i = 0; i < 12; i++) yield { t: (t += 1 / 15), at };
  for (const c of order) {
    const a = START[c], b = ZONES[c];
    for (let i = 1; i <= 20; i++) {
      const s = i / 20;
      at[c] = [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), 0.15 * Math.sin(Math.PI * s)];
      yield { t: (t += 1 / 15), at, held: c };
    }
    for (let i = 0; i < 12; i++) yield { t: (t += 1 / 15), at };
  }
}

test('one tilted view of a sheet gives the table within 5 mm, and moves the focal length from its prior towards the truth', () => {
  const cal = calib(), p = V.onPlane(cal, ...px(0.1, -0.05), 0);
  assert.equal(cal.focalSource, 'fitted');
  assert.ok(cal.intr.f > 255 && cal.intr.f < 305, `f ${cal.intr.f}: prior 256, truth 300`);
  assert.ok(Math.hypot(p.x - 0.1, p.z + 0.05) < 5e-3);
});

test('lime is tracked only when enabled and remains unassigned to a target', () => {
  const tr = V.createTracker(calib(), { includeFourthCube: true });
  const at = { ...Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]])), lime: [0.08, -0.15, 0] };
  let out;
  for (let i = 0; i < 12; i++) out = tr.step(draw(at), [], i / 15);
  assert.ok(out.cubes.lime);
  assert.equal(out.cubes.lime.id, 'cube-04');
  assert.equal(out.cubes.lime.target, null);
  assert.equal(out.cubes.lime.target_status, 'Detected — Target Unverified');
  tr.setIncludeFourthCube(false);
  out = tr.step(draw(at), [], 12 / 15);
  assert.equal(Object.hasOwn(out.cubes, 'lime'), false);
});

test('corners in the wrong order or mirrored are refused; a view from straight above falls back to an assumed focal length', () => {
  assert.equal(V.calibrate([...CORNERS].reverse(), SHEET, 320, 240), null);
  assert.equal(V.calibrate([CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]], SHEET, 320, 240), null);
  assert.equal(V.calibrate([[60, 60], [260, 60], [260, 200], [60, 200]], SHEET, 320, 240).focalSource, 'assumed');
});

test('cubes are told apart from same-coloured zones, followed in 3D, and the pick order is recovered', () => {
  const tr = V.createTracker(calib()), order = ['yellow', 'red', 'blue'], up = [];
  let out;
  for (const { t, at, held } of demo(order)) {
    out = tr.step(draw(at), [], t);
    const c = held && out.cubes[held];
    if (c && c.source === 'size') up.push(Math.hypot(c.pos.x - at[held][0], c.pos.z - at[held][1], c.pos.h - 0.025 - at[held][2]));
    if (t > 0.5 && t < 0.8) for (const [k, p] of Object.entries(START)) assert.ok(Math.hypot(out.cubes[k].pos.x - p[0], out.cubes[k].pos.z - p[1]) < 0.012, k);
  }
  for (const [c, [x, z]] of Object.entries(ZONES)) assert.ok(Math.hypot(out.zones[c].x - x, out.zones[c].z - z) < 0.006, `zone ${c}`);
  assert.deepEqual(out.events.filter((e) => e.type === 'grasp').map((e) => e.color), order);
  assert.deepEqual(out.events.filter((e) => e.type === 'place').map((e) => e.color), order);
  up.sort((a, b) => a - b);
  assert.ok(up.length > 15 && up[up.length >> 1] < 0.03, `median carried error ${up[up.length >> 1]} over ${up.length}`);
});

test('a small camera bump is followed; a large one stops tracking instead of inventing moves', () => {
  const at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]]));
  const run = (shift) => {
    const tr = V.createTracker(calib());
    let out;
    for (let i = 0; i < 50; i++) out = tr.step(draw(at, i < 20 ? [0, 0] : shift), [], i / 15);
    return out;
  };
  const small = run([6, 4]), large = run([45, 20]);
  assert.deepEqual(small.events, []);
  assert.ok(Math.hypot(small.shift[0] - 6, small.shift[1] - 4) < 1);
  assert.equal(small.cameraMoved, false);
  assert.equal(large.cameraMoved, true);
});

test('a cube nobody can see keeps its last place and is marked hidden', () => {
  const tr = V.createTracker(calib()), at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]]));
  let out;
  for (let i = 0; i < 15; i++) out = tr.step(draw(at), [], i / 15);
  const before = out.cubes.red.pos;
  for (let i = 15; i < 22; i++) out = tr.step(draw({ ...at, red: null }), [], i / 15);
  assert.equal(out.cubes.red.stale, true);
  assert.deepEqual(out.cubes.red.pos, before);
});

test('a look-alike elsewhere on the table does not pull a placed cube off its zone', () => {
  const tr = V.createTracker(calib()), at = { ...Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]])) };
  let out, t = 0;
  for (const s of demo(['yellow'])) out = tr.step(draw(s.at), [], (t = s.t));
  assert.equal(out.cubes.yellow.state, 'placed');
  for (let i = 0; i < 15; i++) { // another object in shadow now reads as yellow where the blue cube stood
    const img = draw({ ...at, yellow: null, blue: null });
    R.fillPoly(img, R.boxHull(cam, { x: START.blue[0], y: TOP + 0.025, z: START.blue[1] }, 0.025, 0.025, 0.025, [0, 0]), RGB.yellow);
    out = tr.step(img, [], (t += 1 / 15));
  }
  assert.equal(out.cubes.yellow.state, 'placed');
});

test('random click errors are reduced by the zones, which are equal squares of known size', () => {
  const r = CR.world.rng(3), at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]])), img = draw(at);
  const marks = [...Object.values(ZONES), ...Object.values(START)];
  const error = (cal) => { // mean error of all distances between known table points
    const q = marks.map(([x, z]) => V.onPlane(cal, ...px(x, z), 0)), e = [];
    marks.forEach((a, i) => marks.slice(i + 1).forEach((b, j) => e.push(Math.abs(Math.hypot(q[i].x - q[i + 1 + j].x, q[i].z - q[i + 1 + j].z) - Math.hypot(a[0] - b[0], a[1] - b[1])))));
    return e.reduce((x, v) => x + v, 0) / e.length;
  };
  let before = 0, after = 0;
  for (let k = 0; k < 20; k++) {
    const cal = V.calibrate(CORNERS.map(([u, v]) => [u + r.range(-3, 3), v + r.range(-3, 3)]), SHEET, SIZE.w, SIZE.h), tr = V.createTracker(cal);
    for (let i = 0; i < 8; i++) tr.step(img, [], i / 15);
    before += error(cal) / 20;
    after += error(tr.cal) / 20;
  }
  assert.ok(after < 0.8 * before, `${after} after, ${before} before`);
});

test('a carried cube that disappears over its own zone sinks onto it and does not hang in the air', () => {
  const tr = V.createTracker(calib()), at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]]));
  let out, t = 0;
  for (let i = 0; i < 12; i++) out = tr.step(draw(at), [], (t += 1 / 15));
  for (let i = 1; i <= 16; i++) { // across at 12 cm, stopping just above and beside the zone
    const s = i / 18;
    at.red = [START.red[0] + s * (ZONES.red[0] - START.red[0]), START.red[1] + s * (ZONES.red[1] - START.red[1]), i < 14 ? 0.12 : 0.08];
    out = tr.step(draw(at), [], (t += 1 / 15));
  }
  assert.equal(out.cubes.red.state, 'carried');
  const from = out.cubes.red.pos.h, heights = [];
  for (let i = 0; i < 9; i++) heights.push(tr.step(draw({ ...at, red: null }), [], (t += 1 / 15)).cubes.red.pos.h);
  assert.ok(from > 0.04 && heights[4] - 0.025 < 0.4 * (from - 0.025), `${from} then ${heights}`);
  assert.equal(tr.cubes.red.state, 'placed');
  assert.deepEqual([tr.events.at(-1).basis, tr.events.at(-1).inferred], ['vanished at its zone', undefined]);
});

const resting = () => Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]]));
const watch = (tr, cubes, seconds, t) => { let out; for (let i = 0; i < seconds * 15; i++) out = tr.step(draw(cubes), [], (t += 1 / 15)); return { out, t }; };

test('a resting cube covered for 2 s and shown again in place never moved: the guessed pick is withdrawn', () => {
  const tr = V.createTracker(calib()), at = resting(), events = tr.events;
  let { t, out } = watch(tr, at, 1, 0);
  const home = out.cubes.red.pos;
  ({ t, out } = watch(tr, { ...at, red: null }, 2, t));
  assert.deepEqual(events.map((e) => [e.type, e.inferred]), [['grasp', true], ['place', true]]);
  ({ out } = watch(tr, at, 1, t));
  assert.equal(out.cubes.red.state, 'rest');
  assert.ok(Math.hypot(out.cubes.red.pos.x - home.x, out.cubes.red.pos.z - home.z) < 0.01);
  assert.equal(out.events, events, 'callers hold this array');
  assert.deepEqual(events, []);
});

test('a pause is not time spent looking: a 5 s jump with one missed frame moves nothing', () => {
  const tr = V.createTracker(calib()), at = resting();
  const { t } = watch(tr, at, 1, 0);
  tr.step(draw({ ...at, red: null }), [], t + 5);
  const { out } = watch(tr, at, 0.5, t + 5);
  assert.equal(out.cubes.red.state, 'rest');
  assert.deepEqual(out.events, []);
});

test('a pick nobody saw is still inferred when the cube does not come back', () => {
  const tr = V.createTracker(calib()), at = resting(), gone = { ...at, red: null };
  let { t, out } = watch(tr, at, 1, 0);
  ({ t, out } = watch(tr, gone, 2, t));
  ({ out } = watch(tr, { ...at, red: [...ZONES.red, 0] }, 2, t));
  assert.equal(out.cubes.red.state, 'placed');
  assert.deepEqual(out.events.map((e) => [e.type, e.color, e.inferred]), [['grasp', 'red', true], ['place', 'red', true]]);
  assert.equal(out.events[1].basis, 'not seen');
  assert.equal(out.events[1].position, 'zone centre');
});

test('a carried cube with fingers over a quarter of it keeps its place and height', () => {
  const tr = V.createTracker(calib()), at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]])), live = [];
  let t = 0;
  for (let i = 0; i < 20; i++) tr.step(draw(at), [], (t += 1 / 15));
  for (let i = 1; i <= 24; i++) {
    const s = i / 24;
    at.red = [START.red[0] + s * (ZONES.red[0] - START.red[0]), START.red[1] + s * (ZONES.red[1] - START.red[1]), 0.18 * Math.sin(Math.PI * s)];
    const img = draw(at), hull = R.boxHull(cam, { x: at.red[0], y: TOP + at.red[2] + 0.025, z: at.red[1] }, 0.025, 0.025, 0.025, [0, 0]), us = hull.map((p) => p[0]), vs = hull.map((p) => p[1]);
    const lo = Math.min(...us), hi = Math.max(...us), side = 0.125 * (hi - lo), up = Math.min(...vs) - 3, down = Math.max(...vs) + 3;
    for (const [a, b] of [[lo - 8, lo + side], [hi - side, hi + 8]]) R.fillPoly(img, [[a, up], [b, up], [b, down], [a, down]], [150, 105, 75]);
    const c = tr.step(img, [], (t += 1 / 15)).cubes.red, p = [at.red[0], at.red[1], at.red[2] + 0.025];
    if (c.state !== 'carried' || c.stale) continue;
    live.push(Math.hypot(c.pos.x - p[0], c.pos.z - p[1], c.pos.h - p[2]));
  }
  for (let i = 0; i < 12; i++) tr.step(draw(at), [], (t += 1 / 15));
  live.sort((a, b) => a - b);
  assert.equal(tr.cubes.red.state, 'placed');
  assert.ok(live.length > 12 && live[live.length >> 1] < 0.055, `median ${live[live.length >> 1]} over ${live.length}`); // judged by area alone: 11 cm
  assert.equal(tr.cubes.red.track.length, live.length);
});

test('with no zone found nothing is logged, and no cube is placed outside the watched area', () => {
  const tr = V.createTracker(calib(), { reach: 0.2 }), bare = (x) => { const img = R.makeImage(SIZE.w, SIZE.h, [200, 200, 198]); R.fillPoly(img, R.boxHull(cam, { x, y: TOP + 0.025, z: 0 }, 0.025, 0.025, 0.025, [0, 0]), RGB.red); return img; };
  let out;
  for (let i = 0; i < 45; i++) out = tr.step(bare(-0.15 + 0.01 * i), [], i / 15);
  assert.deepEqual(out.events, []);
  for (const c of Object.values(out.cubes)) assert.ok(Math.abs(c.pos.x) <= 0.2, `x ${c.pos.x}`);
});

test('the camera moving before any zone is found stops tracking, with nothing logged', () => {
  const tr = V.createTracker(calib()), at = resting();
  const bare = (du) => { const img = R.makeImage(SIZE.w, SIZE.h, [200, 200, 198]); for (const [c, p] of Object.entries(at)) R.fillPoly(img, R.boxHull(cam, { x: p[0], y: TOP + 0.025, z: p[1] }, 0.025, 0.025, 0.025, [du, 0]), RGB[c]); return img; };
  let out;
  for (let i = 0; i < 30; i++) out = tr.step(bare(i < 15 ? 0 : 40), [], i / 15);
  assert.equal(out.cameraMoved, true);
  assert.deepEqual(out.events, []);
});

test('a guess about one cube never deletes a real event of another, and a wrongly guessed cube is found again', () => {
  const tr = V.createTracker(calib()), at = Object.fromEntries(Object.entries(START).map(([c, p]) => [c, [...p, 0]]));
  let t = 0;
  const show = (n, hidden = []) => { for (let i = 0; i < n; i++) tr.step(draw(Object.fromEntries(Object.entries(at).map(([c, p]) => [c, hidden.includes(c) ? null : p]))), [], (t += 1 / 15)); };
  const carry = (c, to, hidden) => { const a = at[c]; for (let i = 1; i <= 20; i++) { const s = i / 20; at[c] = [a[0] + s * (to[0] - a[0]), a[1] + s * (to[1] - a[1]), 0.15 * Math.sin(Math.PI * s)]; show(1, hidden); } };
  show(12);
  carry('red', [0.2, -0.12]); // red is lifted, and hidden before it lies still
  carry('yellow', ZONES.yellow, ['red']);
  show(20, ['red']);
  at.red = [...START.red, 0];
  show(20);
  assert.deepEqual(tr.events.filter((e) => e.color === 'yellow').map((e) => e.type), ['grasp', 'place']);
  assert.equal(tr.cubes.red.state, 'rest');
  show(25, ['blue']); // covered, nudged 6 cm meanwhile, then shown again
  assert.equal(tr.cubes.blue.state, 'placed', 'the guess');
  at.blue = [START.blue[0] + 0.06, START.blue[1], 0];
  show(25);
  assert.equal(tr.cubes.blue.state, 'rest');
  assert.ok(Math.hypot(tr.cubes.blue.home.x - at.blue[0], tr.cubes.blue.home.z - at.blue[1]) < 0.015);
});

// A flat open hand (m) whose thumb, index and middle tips meet at the origin.
const SHAPE = Array.from({ length: 21 }, (_, i) => [((i % 4) - 1.5) * 0.02, -0.1 + 0.005 * i]);
for (const [i, x, y] of [[0, 0, 0.09], [1, -0.03, 0.06], [4, -0.02, 0], [5, -0.03, 0], [6, -0.03, -0.043], [8, 0.01, 0], [9, -0.005, -0.005], [10, -0.005, -0.052], [12, 0.01, 0], [13, 0.015, 0], [14, 0.015, -0.043], [17, 0.033, 0.01], [18, 0.033, -0.024]]) SHAPE[i] = [x, y];

// The same carry with the cube drawn 8% too large in the air (glare, blur): alone, its size puts it about 6 cm too high.
function carryRed(tr, bigger) {
  const at = resting(), states = [], truth = [];
  let t = 0;
  const hand = (p, h) => { // finger tips on the cube
    const Z = V.depthOf(tr.cal, { x: p[0], z: p[1], h }), tip = px(p[0], p[1], h), k = tr.cal.intr.f / Z;
    return [{ landmarks: SHAPE.map(([x, y]) => [(tip[0] + k * x) / SIZE.w, (tip[1] + k * y) / SIZE.h]), world: SHAPE.map(([x, y]) => [x, y, 0]) }];
  };
  const step = (hands, carried) => { states.push(tr.step(draw(at), hands, (t += 1 / 15))); truth.push(carried ? [...at.red] : null); };
  for (let i = 0; i < 15; i++) step([]);
  for (let i = 0; i < 6; i++) step(hand(at.red, 0.025));
  for (let i = 1; i <= 24; i++) {
    const s = i / 24, h = 0.15 * Math.sin(Math.PI * s), x = START.red[0] + s * (ZONES.red[0] - START.red[0]), z = START.red[1] + s * (ZONES.red[1] - START.red[1]);
    const seem = V.depthOf(tr.cal, { x, z, h: h + 0.025 }) * (1 - 1 / bigger); // nearer along the ray = larger in the picture
    const eye = V.eyeOf(tr.cal), by = 1 - seem / V.depthOf(tr.cal, { x, z, h: h + 0.025 });
    at.red = [eye.x + by * (x - eye.x), eye.z + by * (z - eye.z), eye.h + by * (h + 0.025 - eye.h) - 0.025];
    step(hand([x, z], h + 0.025), true);
    truth[truth.length - 1] = [x, z, h + 0.025];
  }
  at.red = [...ZONES.red, 0];
  for (let i = 0; i < 12; i++) step([]);
  const error = (list) => list.flatMap((s, i) => (truth[i] && s.cubes.red.state === 'carried' ? [Math.hypot(s.cubes.red.pos.x - truth[i][0], s.cubes.red.pos.z - truth[i][1], s.cubes.red.pos.h - truth[i][2])] : [])).sort((a, b) => a - b);
  return { states, error, truth };
}
const middle = (a) => a[a.length >> 1];

test('a cube that looks 8% too large is corrected by the hand and by starting on the table', () => {
  const tr = V.createTracker(calib()), { states, error } = carryRed(tr, 1.08), whole = tr.finish(states);
  const live = error(states), after = error(whole);
  assert.ok(live.length > 15);
  assert.ok(middle(live) < 0.03 && middle(after) < 0.03, `live ${middle(live)}, recording ${middle(after)}`);
});

test('the pass over a recording changes only carried cubes and how far away hands are, and leaves its input alone', () => {
  const tr = V.createTracker(calib()), { states } = carryRed(tr, 1.08), copy = JSON.stringify(states), whole = tr.finish(states);
  assert.equal(JSON.stringify(states), copy);
  assert.equal(whole.length, states.length);
  whole.forEach((s, i) => {
    assert.deepEqual(s.cubes.blue, states[i].cubes.blue);
    if (states[i].cubes.red && states[i].cubes.red.state !== 'carried') assert.deepEqual(s.cubes.red, states[i].cubes.red);
    s.hands.forEach((hand, j) => hand.forEach((p, q) => { const [a, b] = [p, states[i].hands[j][q]].map((x) => CR.lift3d.projectPoint(tr.cal, x.x, x.z, x.h)); assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.01); }));
  });
  assert.ok(states.some((s) => s.holding[0] === 'red'));
});

test('a hand lying still is put on the table and never inside it, whatever size it seems', () => {
  for (const size of [0.8, 1.3]) {
    const tr = V.createTracker(calib()), [u, v] = px(0.1, 0.1), k = (tr.cal.intr.f / V.depthOf(tr.cal, { x: 0.1, z: 0.1, h: 0 })) * size;
    const hand = [{ landmarks: SHAPE.map(([x, y]) => [(u + k * x) / SIZE.w, (v + k * y) / SIZE.h]), world: SHAPE.map(([x, y]) => [x, y, 0]) }];
    let out;
    for (let i = 0; i < 20; i++) out = tr.step(draw(resting()), hand, i / 15);
    const low = Math.min(...out.hands[0].map((p) => p.h));
    assert.ok(low > 0 && low < 0.02, `size ${size}: lowest joint ${low}`);
  }
});

test('a jolted camera is noticed without any zone; a person moving in part of the picture is not taken for one', () => {
  const r = CR.world.rng(5), texture = Array.from({ length: 400 }, () => [r.range(0, 420), r.range(0, 340), r.range(60, 230)]);
  const scene = (du, person) => {
    const img = R.makeImage(SIZE.w, SIZE.h, [200, 200, 198]);
    for (const [x, y, g] of texture) R.fillPoly(img, [[x - du, y], [x + 14 - du, y], [x + 14 - du, y + 14], [x - du, y + 14]], [g, g, g]);
    if (person !== null) R.fillPoly(img, [[person, 0], [person + 110, 0], [person + 110, 240], [person, 240]], [90, 90, 95]);
    return img;
  };
  const run = (frames) => { const tr = V.createTracker(calib()); return frames.map((f, i) => tr.step(f, [], i / 15).cameraMoved).some(Boolean); };
  assert.equal(run(Array.from({ length: 40 }, (_, i) => scene(0, 8 * i))), false);
  assert.equal(run(Array.from({ length: 40 }, (_, i) => scene(i < 20 ? 0 : 60, null))), true);
});

test('the video camera matrices put table points on the pixels the calibration gives', () => {
  const cal = V.calibrate(CORNERS.map(([u, v]) => [u + 2, v - 3]), SHEET, SIZE.w, SIZE.h), moved = { ...cal, intr: { ...cal.intr, cx: cal.intr.cx + 5, cy: cal.intr.cy - 4 } };
  const mul = (m, v) => [0, 1, 2, 3].map((r) => m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3]);
  for (const c of [cal, moved]) for (const [x, z, h] of [[0, 0, 0], [0.2, -0.1, 0.15], [-0.15, 0.12, 0.05]]) {
    const { view, projection } = V.viewMatrices(c), q = mul(projection, mul(view, [x, h, z, 1])), p = CR.lift3d.projectPoint(c, x, z, h);
    assert.ok(Math.hypot(((q[0] / q[3] + 1) / 2) * SIZE.w - 0.5 - p[0], ((1 - q[1] / q[3]) / 2) * SIZE.h - 0.5 - p[1]) < 0.01);
    assert.ok(Math.abs(q[2] / q[3]) < 1);
  }
});

test('the turn of a paper and of a cube resting on the table is read from the picture', () => {
  const turned = (x, z, s, yaw) => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => [x + (s / 2) * (a * Math.cos(yaw) - b * Math.sin(yaw)), z + (s / 2) * (a * Math.sin(yaw) + b * Math.cos(yaw))]);
  const img = R.makeImage(SIZE.w, SIZE.h, [200, 200, 198]), tr = V.createTracker(calib()), quarter = (a) => Math.abs(((((a % (Math.PI / 2)) + Math.PI * 0.75) % (Math.PI / 2)) - Math.PI / 4));
  for (const [c, [x, z]] of Object.entries(ZONES)) R.fillPoly(img, turned(x, z, 0.105, c === 'red' ? 0.35 : 0).map((p) => px(...p)), RGB[c]);
  R.fillPoly(img, turned(...START.red, 0.05, 0.5).map((p) => px(...p, 0.05)), RGB.red);
  for (const [i, j] of [[0, 1], [1, 2], [2, 3], [3, 0]]) { const q = turned(...START.red, 0.05, 0.5); R.fillPoly(img, [px(...q[i]), px(...q[j]), px(...q[j], 0.05), px(...q[i], 0.05)], RGB.red); }
  let out;
  for (let i = 0; i < 20; i++) out = tr.step(img, [], i / 15);
  assert.ok(quarter(out.zones.red.yaw - 0.35) < 0.1 && quarter(out.zones.blue.yaw) < 0.1, `zones ${out.zones.red.yaw}, ${out.zones.blue.yaw}`);
  assert.ok(quarter(out.cubes.red.yaw - 0.5) < 0.15, `cube ${out.cubes.red.yaw}`);
});

test('a camera that drifts after a carry does not move that carry in the pass over the recording', () => {
  const path = (drift) => {
    const tr = V.createTracker(calib()), states = [];
    let i = 0;
    for (const { t, at } of demo(['yellow'])) states.push(tr.step(draw(at, i++ < 34 ? [0, 0] : drift), [], t));
    const last = { ...states.at(-1).cubes }, end = states.at(-1).t;
    for (let k = 1; k < 20; k++) states.push(tr.step(draw({ ...resting(), yellow: [...ZONES.yellow, 0] }, drift), [], end + k / 15));
    assert.ok(last.yellow && Math.hypot(states.at(-1).shift[0] - drift[0], states.at(-1).shift[1] - drift[1]) < 1);
    const p = V.onPlane(tr.calAt(states[5]), ...px(0.1, 0.1), 0), whole = tr.finish(states).slice(0, 32).filter((s) => s.cubes.yellow?.state === 'carried').map((s) => s.cubes.yellow.pos);
    return { whole, p };
  };
  const still = path([0, 0]), moved = path([7, 5]);
  assert.ok(still.whole.length > 10 && still.whole.length === moved.whole.length);
  still.whole.forEach((p, i) => assert.ok(Math.hypot(p.x - moved.whole[i].x, p.z - moved.whole[i].z) < 0.004, `frame ${i}`));
  assert.ok(Math.hypot(still.p.x - moved.p.x, still.p.z - moved.p.z) < 0.002);
});
