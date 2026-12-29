const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'raster', 'human-demo', 'lift3d', 'h2r', 'cube-mode', 'layout']) require(`../web/core/${f}.js`);
const CR = globalThis.CR;

test('global cube mode defaults to the verified three-color PS-2 task', () => {
  CR.cubeMode.set(false);
  assert.deepEqual(CR.cubeMode.snapshot(), {
    include_fourth_cube: false,
    detected_colors: ['red', 'blue', 'yellow'],
    verified_sort_colors: ['red', 'blue', 'yellow'],
    unverified_target_colors: [],
  });
});

test('the one global toggle is rendered in the shared navigation used by Simulation and Human arm', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const read = (file) => fs.readFileSync(path.join(__dirname, '../web', file), 'utf8');
  assert.match(read('ui/nav.js'), /cr-include-fourth-cube/);
  for (const page of ['simulation.html', 'human-arm.html', 'pipeline.html']) {
    assert.match(read(page), /core\/cube-mode\.js/);
    assert.match(read(page), /ui\/nav\.js/);
  }
  assert.doesNotMatch(read('pipeline.html'), /id="includeFourthCube"/);
});

test('lime detection is opt-in and carries a stable ID with no target', () => {
  const rgba = new Uint8ClampedArray(4 * 4 * 4);
  for (let i = 0; i < 16; i++) rgba.set([184, 245, 108, 255], i * 4);
  const image = { w: 4, h: 4, data: rgba };
  assert.equal(CR.lift3d.classify(184, 245, 108), 6);
  assert.equal(Object.hasOwn(CR.lift3d.detect(image).cubes, 'lime'), false);
  assert.ok(CR.lift3d.detect(image, { includeFourthCube: true }).cubes.lime);
  CR.cubeMode.set(true);
  assert.equal(CR.cubeMode.idFor('lime'), 'cube-04');
  assert.equal(CR.cubeMode.targetFor('lime', { lime: { x: 1 } }), null);
  assert.equal(CR.cubeMode.status('lime', {}), 'Detected — Target Unverified');
});

test('the shared mode reaches RGB reconstruction without adding lime to task targets', () => {
  const processed = CR.h2r.processClip(CR.demo.makeClip(0), { includeFourthCube: true });
  assert.equal(processed.recon.includeFourthCube, true);
  assert.ok(Object.hasOwn(processed.recon.cubes, 'lime'));
  assert.equal(processed.recon.cubes.lime.target, null);
  assert.equal(processed.recon.cubes.lime.id, 'cube-04');
  assert.equal(CR.h2r.targetsFrom(processed.recon, ['red', 'blue', 'yellow']).some((target) => target.color === 'lime'), false);
});

test('simulation adds a seeded lime cube and matching bin when enabled', () => {
  const world = CR.world.makeWorld(1847, { includeFourthCube: true });
  assert.equal(world.cubes.length, 4);
  const generatedLime = world.cubes.find((cube) => cube.color === 'lime');
  assert.equal(generatedLime.positionSource, 'seeded simulator spawn');
  assert.equal(world.bins.length, 4);
  assert.ok(CR.world.binFor(world, 'lime'));
  assert.equal(CR.world.binFor(world, 'lime').positionSource, 'seeded simulator bin');
  assert.equal(world.configuration.fourth_cube_status, 'simulator-generated cube and bin positions');
  const missing = CR.world.makeWorld(1847, { includeFourthCube: true, layout: { bins: ['red', 'blue', 'yellow'] } });
  assert.equal(missing.cubes.length, 4);
  assert.equal(missing.bins.length, 4);
  assert.ok(CR.world.binFor(missing, 'lime'));
  const ep = CR.runner.createEpisode(1847, {
    includeFourthCube: true,
    layout: { cubes: { lime: { x: 0.12, z: 0.24 } } },
  });
  const lime = ep.world.cubes.find((cube) => cube.color === 'lime');
  assert.ok(lime);
  assert.deepEqual(lime.pos, { x: 0.12, y: CR.world.TABLE.top + CR.world.CUBE / 2, z: 0.24 });
  assert.equal(lime.targetStatus, 'Simulator target assigned');
  assert.equal(CR.world.cubeInBin(ep.world, lime), false);
  assert.equal(ep.plan.includes('lime'), true);
  assert.equal(ep.world.bins.length, 4);
  const result = CR.runner.runEpisode(1847, { includeFourthCube: true, maxTime: 0.05, layout: { cubes: { lime: { x: 0.12, z: 0.24 } } } });
  assert.deepEqual(Object.keys(result.perObject).sort(), ['blue', 'lime', 'red', 'yellow']);
  assert.equal(result.unverifiedTargets.length, 0);
});

test('four-cube mode accepts every pick-order permutation and keeps one matching bin per color', () => {
  const colors = ['red', 'blue', 'yellow', 'lime'];
  const permutations = (items) => items.length ? items.flatMap((item, i) => permutations(items.filter((_, j) => j !== i)).map((rest) => [item, ...rest])) : [[]];
  for (const order of permutations(colors)) {
    const instruction = `Sort the ${order.join(', ')} cubes into their matching bins.`;
    const ep = CR.runner.createEpisode(1847, { includeFourthCube: true, instruction, maxTime: 0.01 });
    assert.deepEqual(ep.plan, order);
    assert.equal(ep.world.cubes.length, 4);
    assert.equal(ep.world.bins.length, 4);
    for (const color of colors) assert.ok(CR.world.binFor(ep.world, color), `${color} bin missing for ${order}`);
  }
});

test('new seeds shuffle cube placements and cover all 24 four-bin permutations', () => {
  const signatures = new Set();
  for (let seed = 0; seed < 1000; seed++) {
    const world = CR.world.makeWorld(seed, { includeFourthCube: true });
    signatures.add(world.bins.map((bin) => bin.color).join(','));
  }
  assert.equal(signatures.size, 24);
  const a = CR.world.makeWorld(1847, { includeFourthCube: true });
  const b = CR.world.makeWorld(1848, { includeFourthCube: true });
  assert.notDeepEqual(a.cubes.map((cube) => cube.pos), b.cubes.map((cube) => cube.pos));
});

test('four-cube scripted Studio episode can place all four colors in their matching bins', () => {
  const result = CR.runner.runEpisode(1847, { includeFourthCube: true, maxTime: 50, perceptionNoise: 0, calibrationBias: 0, policyResidual: 0 });
  assert.equal(result.success, true);
  assert.deepEqual(result.perObject, { red: true, blue: true, yellow: true, lime: true });
  assert.ok(result.events.some((event) => event.type === 'place' && event.color === 'lime'));
});

test('four-cube judge layouts export the extra cube, bin slot and task order', () => {
  const world = CR.world.makeWorld(1847, { includeFourthCube: true });
  const draft = CR.layout.fromWorld(world, true);
  assert.equal(draft.cubes.length, 4);
  assert.equal(draft.bins.length, 4);
  assert.deepEqual(CR.layout.validate(draft, true), []);
  const file = CR.layout.toFile(draft, true).layouts[CR.layout.SEED];
  assert.equal(file.cubes.length, 4);
  assert.equal(file.bins.length, 4);
  assert.deepEqual(file.pick_order, ['red', 'blue', 'yellow', 'lime']);
});

test('off mode keeps the existing episode counts and score denominator', () => {
  const ep = CR.runner.runEpisode(1847, { maxTime: 0.05 });
  assert.equal(ep.configuration.include_fourth_cube, false);
  assert.deepEqual(ep.configuration.verified_sort_colors, ['red', 'blue', 'yellow']);
  assert.equal(Object.hasOwn(ep.perObject, 'lime'), false);
});
