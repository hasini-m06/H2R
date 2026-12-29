const test = require('node:test');
const assert = require('node:assert/strict');
require('../web/core/run-record.js');

const base = {
  schema: 'code-red/run@1', run_id: 'g1_model_seed1', simulator: 'isaac', fixture: false,
  mode: 'model', policy: { kind: 'groot', name: 'human/checkpoint-10' },
  checkpoint: { name: 'human/checkpoint-10', sha256: 'a'.repeat(64) },
  git: { sha: 'b'.repeat(40), dirty: true }, args: ['--groot', '127.0.0.1:5555'],
  cubes: [{ color: 'red', outcome: 'sorted', label: null, attempts: 1, final_position: [0, 0, 1],
    in_correct_bin: true, verified_pick_place: true }],
  attempts: 1, retries: 0, drops: 0, falls: null, time_s: 10,
  layout: { cubes: [['red', 0, 0]], bins: [['red', 0, 0]], pick_order: ['red'] },
  events: [{ t: 1, type: 'grasp', cube: 'red', cube_index: 0 }, { t: 2, type: 'release', cube: 'red', cube_index: 0 },
    { t: 3, type: 'place', cube: 'red', cube_index: 0 }],
  policy_action_count: 4, initial_state: { verification: { verified: true } },
  cubes_in_correct_bins: 1, verified_pick_place_count: 1, final_positions: { cube_red: [0, 0, 1] },
  video: null, camera_image: null,
};

test('a complete model record with checkpoint, actions and verified initial state passes', () => {
  assert.equal(CR.runRecord.validate(base), null);
});

test('mode and policy must match, and a real model record without a checkpoint hash is rejected', () => {
  assert.match(CR.runRecord.validate({ ...base, mode: 'scripted' }), /mode and policy kind/);
  assert.match(CR.runRecord.validate({ ...base, checkpoint: { name: 'human/checkpoint-10' } }), /checkpoint name or SHA-256/);
});

test('a real model record needs policy actions and a passing reset check', () => {
  assert.match(CR.runRecord.validate({ ...base, policy_action_count: 0 }), /arguments or policy actions/);
  assert.match(CR.runRecord.validate({ ...base, initial_state: { verification: { verified: false } } }), /verified initial state/);
});
