const test = require('node:test');
const assert = require('node:assert/strict');
require('../web/core/world.js');
require('../web/ui/recon-view.js');

const { world } = globalThis.CR;
const { tableXYZ, coordinateLines } = globalThis.CR.reconView;

test('RGB live coordinates map table X, forward Y and above-table Z in metres', () => {
  assert.deepEqual(tableXYZ({ x: 0.245, z: 0.38, h: 0.065 }), { x: 0.245, y: -0.38, z: 0.065 });
});

test('reconstruction scene height is made table-relative without mixing axes', () => {
  const xyz = tableXYZ({ x: -0.12, y: world.TABLE.top + 0.09, z: 0.31 });
  assert.equal(xyz.x, -0.12); assert.equal(xyz.y, -0.31); assert.ok(Math.abs(xyz.z - 0.09) < 1e-12);
});

test('coordinate labels use stable IDs, estimated values and available uncertainty only', () => {
  assert.deepEqual(coordinateLines('red', { x: 0.245, z: 0.38, h: 0.065 }, 0.012, 'RGB estimate'), [
    'cube-01', 'X: 0.245 m', 'Y: -0.380 m', 'Z: 0.065 m', 'RGB estimate · σZ 0.012 m',
  ]);
  assert.equal(coordinateLines('red', { x: 0.245, z: 0.38, h: 0.065 }, null, 'RGB estimate', Math.PI / 2)[4], 'RGB estimate · yaw 90°');
  assert.deepEqual(coordinateLines('blue', { x: 0.1, z: 0.2 }, null), ['cube-02', 'XYZ unavailable', '', '', 'RGB estimate']);
});
