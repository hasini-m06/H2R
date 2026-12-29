const test = require('node:test');
const assert = require('node:assert');
const { baseDrive: B } = require('../web/core/base-drive');

test('W moves forward (+z), S back, A to the robot left (+x), D right', () => {
  assert.deepEqual(B.step({ x: 0, z: 0 }, ['KeyW'], 1), { x: 0, z: B.SPEED });
  assert.deepEqual(B.step({ x: 0, z: 0 }, ['KeyS'], 1), { x: 0, z: -B.SPEED });
  assert.deepEqual(B.step({ x: 0, z: 0 }, ['KeyA'], 1), { x: B.SPEED, z: 0 });
  assert.deepEqual(B.step({ x: 0, z: 0 }, ['KeyD'], 1), { x: -B.SPEED, z: 0 });
});

test('diagonal movement is not faster than straight movement', () => {
  const p = B.step({ x: 0, z: 0 }, ['KeyW', 'KeyA'], 1);
  assert.ok(Math.abs(Math.hypot(p.x, p.z) - B.SPEED) < 1e-12);
});

test('the base stops at the floor limit and keeps no momentum', () => {
  assert.deepEqual(B.step({ x: 0, z: B.LIMIT - 0.01 }, ['KeyW'], 10), { x: 0, z: B.LIMIT });
  assert.deepEqual(B.step({ x: 0, z: 0 }, [], 1), { x: 0, z: 0 });
  assert.deepEqual(B.step({ x: 0, z: 0 }, ['KeyQ', 'Space'], 1), { x: 0, z: 0 });
});

test('home is exactly the start position', () => {
  assert.equal(B.atHome({ x: 0, z: 0 }), true);
  assert.equal(B.atHome({ x: 0.01, z: 0 }), false);
});
