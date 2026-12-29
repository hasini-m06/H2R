const test = require('node:test');
const assert = require('node:assert');
const CR = require('../web/core/humanoid-control');

test('no official walking controller is installed, so no walking is claimed', () => {
  assert.equal(CR.humanoidControl.officialController, null);
  assert.equal(CR.humanoidControl.locomotionReady, false);
  assert.match(CR.humanoidControl.status(), /not installed · body slide only/);
});
