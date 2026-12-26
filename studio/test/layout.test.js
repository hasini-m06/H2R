// Judge layouts: validation, the exported file shape, and the round trip into an episode.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'layout']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;
const L = CR.layout;

const good = () => ({ cubes: [['red', -0.18, 0.19], ['blue', -0.09, 0.19], ['yellow', 0.18, 0.26]], bins: ['yellow', 'red', 'blue'] });

test('validate: a tight layout on the limits passes; each violation gets its own message', () => {
  assert.deepEqual(L.validate(good()), []);
  const one = (change) => {
    const d = good();
    change(d);
    return L.validate(d);
  };
  assert.match(one((d) => (d.cubes[2][1] = 0.2))[0], /yellow cube: x 0.2 is outside/);
  assert.match(one((d) => (d.cubes[2][2] = 0.3))[0], /yellow cube: z 0.3 is outside/);
  assert.match(one((d) => (d.cubes[1][1] = -0.1))[0], /red and blue cubes are 0.080 m apart/);
  assert.match(one((d) => (d.cubes[0][1] = NaN))[0], /red cube: x NaN/);
  assert.deepEqual(one((d) => (d.bins[1] = 'blue')), ['bins: red is used 0 times; use each colour exactly once', 'bins: blue is used 2 times; use each colour exactly once']);
});

test('toFile: the shape isaac/sim/scene.py reads, web frame with no x flip; refused when invalid', () => {
  assert.deepEqual(L.toFile(good()), { layouts: { 30000: {
    cubes: [['red', -0.18, 0.19], ['blue', -0.09, 0.19], ['yellow', 0.18, 0.26]],
    bins: [['yellow', -0.16, 0.37], ['red', 0, 0.37], ['blue', 0.16, 0.37]],
    pick_order: ['red', 'blue', 'yellow'], judge: true,
  } } });
  assert.throws(() => L.toFile({ ...good(), bins: ['red', 'red', 'red'] }), /bins/);
});

test('toRunner puts the episode exactly on the layout, and the policy sorts it', () => {
  const ep = CR.runner.createEpisode(1847, { layout: L.toRunner(good()) });
  assert.deepEqual(L.fromWorld(ep.world), good());
  const r = CR.runner.runEpisode(1847, { layout: L.toRunner(good()) });
  assert.equal(r.success, true, String(r.failure));
});
