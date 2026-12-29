// The run record "code-red/run@1": isaac/sim/record_front.py writes data/runs/<run_id>.{json,mp4,png}, Studio reads
// them. One file per episode (seed). Fields:
//   schema, run_id, created (ISO), simulator "isaac" | "fake", fixture (true = hand-written sample), task, seed
//   mode "model" | "scripted" | "assisted" (assist is ON only in "assisted")
//   policy { kind "groot" | "bc" | "scripted", name }; checkpoint null or { name, sha256 of weights }
//   git { sha, dirty } (dirty ignores untracked files; either may be null); args (record_front's argv)
//   layout { cubes: [[colour, x, z]], bins: [[colour, x, z]], pick_order: [colour] | null }  WEB frame (x = robot's left, +)
//   variation { light: multiplier, table: [r, g, b] 0..1 | null, cube_shade: multiplier }
//   source null (no human clip) | { clip_id, source_seed, jittered, held_out }  - where the LAYOUT came from, not the motion
//   success; cubes [{ color, outcome "sorted" | "failed", label null | one of LABELS, attempts, final_position,
//                    in_correct_bin, verified_pick_place }]
//   attempts, retries, drops (counts); falls null (fixed base: not measured); time_s (simulated seconds)
//   events [{ t: seconds, type "grasp" | "release" | "miss" | "drop" | "place" | "wrong_bin" | "disturb" | "assist",
//             cube: colour | null, cube_index?: integer }]
//   model records also include verified initial_state, policy_action_count, final_positions and separate
//   cubes_in_correct_bins / verified_pick_place_count metrics.
//   video "<run_id>.mp4" | null; camera_image "<run_id>.png" | null (a frame exactly as the policy got it)
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const SCHEMA = 'code-red/run@1';
  const LABELS = ['missed grip', 'dropped', 'wrong bin', 'unfinished'];
  const MODES = ['model', 'scripted', 'assisted'];
  const count = (v) => Number.isInteger(v) && v >= 0;

  // -> null when usable, else why not. Records are files from disk: media names must be the record's own.
  function validate(r) {
    if (!r || r.schema !== SCHEMA) return 'not a code-red/run@1 record';
    if (typeof r.run_id !== 'string' || !/^[\w.-]+$/.test(r.run_id)) return 'bad run_id';
    if (!['isaac', 'fake'].includes(r.simulator) || !MODES.includes(r.mode) || !r.policy || typeof r.policy !== 'object') return 'bad simulator, mode or policy';
    if ((r.mode === 'scripted' && r.policy.kind !== 'scripted')
      || (r.mode === 'model' && !['groot', 'bc'].includes(r.policy.kind))
      || (r.mode === 'assisted' && r.policy.kind !== 'groot')) return 'mode and policy kind do not match';
    if (!Array.isArray(r.cubes) || !r.cubes.every((c) => c && (c.label === null || LABELS.includes(c.label)))) return 'bad cubes';
    if (![r.attempts, r.retries, r.drops].every(count) || !Number.isFinite(r.time_s) || r.falls !== null) return 'bad counts';
    if (!r.layout || !Array.isArray(r.events)) return 'bad layout or events';
    if (r.simulator === 'isaac' && !r.fixture && ['model', 'assisted'].includes(r.mode)) {
      if (!r.checkpoint || typeof r.checkpoint.name !== 'string' || !r.checkpoint.name.trim()
        || !/^[0-9a-f]{64}$/i.test(r.checkpoint.sha256 || '')) return 'model record lacks checkpoint name or SHA-256';
      if (!r.git || !/^(?:[0-9a-f]{40}|[0-9a-f]{64})$/i.test(r.git.sha || '')) return 'model record lacks Git commit';
      if (!Array.isArray(r.args) || !Number.isInteger(r.policy_action_count) || r.policy_action_count < 1) return 'model record lacks arguments or policy actions';
      if (!r.initial_state || !r.initial_state.verification || r.initial_state.verification.verified !== true) return 'model record lacks verified initial state';
      if (!r.final_positions || !Array.isArray(r.cubes) || !r.cubes.every((c) => c && Array.isArray(c.final_position)
        && typeof c.in_correct_bin === 'boolean' && typeof c.verified_pick_place === 'boolean')) return 'model record lacks final placements or per-cube verification';
      if (!Number.isInteger(r.cubes_in_correct_bins) || !Number.isInteger(r.verified_pick_place_count)) return 'model record lacks separate placement metrics';
      if (!r.events.every((e) => e && Number.isFinite(e.t) && typeof e.type === 'string')) return 'model record has invalid tracked events';
    }
    if (r.video !== null && r.video !== `${r.run_id}.mp4`) return 'bad video name';
    if (r.camera_image !== null && r.camera_image !== `${r.run_id}.png`) return 'bad camera image name';
    return null;
  }

  // May a model ID and "ASSIST OFF" be shown as evidence for this record?
  const isProof = (r) => !validate(r) && r.simulator === 'isaac' && !r.fixture && r.mode === 'model'
    && r.policy.kind === 'groot' && Boolean(r.checkpoint && r.checkpoint.sha256);

  // Every reason a record is not proof, for people to read; empty exactly when isProof(r).
  function whyNotProof(r) {
    const bad = validate(r);
    if (bad) return [`invalid record: ${bad}`];
    return [
      r.simulator !== 'isaac' && 'fake simulator, not Isaac',
      r.fixture && 'sample record written by hand',
      r.mode !== 'model' && `${r.mode} run, not the model alone`,
      r.policy.kind !== 'groot' && `policy kind is "${r.policy.kind}", not the fine-tuned model`,
      !(r.checkpoint && r.checkpoint.sha256) && 'no checkpoint hash recorded',
    ].filter(Boolean);
  }

  // Totals over records. falls stays null: the base is fixed, so nothing was measured.
  function scoreboard(records) {
    const sum = (f) => records.reduce((a, r) => a + f(r), 0);
    return {
      runs: records.length,
      sorted: sum((r) => r.cubes.filter((c) => c.outcome === 'sorted').length),
      cubes: sum((r) => r.cubes.length),
      drops: sum((r) => r.drops),
      retries: sum((r) => r.retries),
      falls: null,
      time_s: +sum((r) => r.time_s).toFixed(2),
    };
  }

  CR.runRecord = { SCHEMA, LABELS, MODES, validate, isProof, whyNotProof, scoreboard };
  if (typeof module !== 'undefined') module.exports = CR;
})();
