const test = require('node:test');
const assert = require('node:assert');
const { runRecord: R } = require('../web/core/run-record');
const fixture = require('./fixtures/run-record.json');

const real = { ...fixture, fixture: false };

test('the fixture is a valid record and totals keep falls unmeasured', () => {
  assert.equal(R.validate(fixture), null);
  assert.deepEqual(R.scoreboard([fixture]), { runs: 1, sorted: 1, cubes: 3, drops: 0, retries: 1, falls: null, time_s: 42.5 });
});

test('only a real, hashed Isaac GR00T run is proof', () => {
  assert.equal(R.isProof(real), true);
  for (const patch of [{ fixture: true }, { simulator: 'fake' }, { mode: 'assisted' }, { mode: 'scripted' }, { checkpoint: null }, { policy: { kind: 'bc' } }]) {
    assert.equal(R.isProof({ ...real, ...patch }), false, JSON.stringify(patch));
  }
});

test('media names cannot point outside the record', () => {
  assert.equal(R.validate({ ...real, video: `${real.run_id}.mp4` }), null);
  assert.match(R.validate({ ...real, video: '../../raw/clip.mp4' }), /video/);
  assert.match(R.validate({ ...real, run_id: '../x' }), /run_id/);
});

test('whyNotProof names every failed condition and agrees with isProof', () => {
  const patches = [{}, { fixture: true }, { simulator: 'fake' }, { mode: 'assisted' }, { mode: 'scripted' },
    { checkpoint: null }, { checkpoint: { name: 'x' } }, { policy: { kind: 'bc' } }, { falls: 0 }];
  for (const patch of patches) {
    const r = { ...real, ...patch };
    assert.equal(R.whyNotProof(r).length === 0, R.isProof(r), JSON.stringify(patch));
  }
  assert.equal(R.whyNotProof({ ...real, simulator: 'fake', fixture: true }).length, 2);
});
