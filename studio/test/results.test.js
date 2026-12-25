// Results page: parsing of the saved result files, and the allowlist that serves them.
// Run from the studio folder: node --test
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { resolveRepo } = require('../app/repo-files.js');
require('../web/core/results.js');
const R = globalThis.CR.results;

test('scores are split by run and split; assisted only when the row says so', () => {
  const row = (episode, success, extra) => JSON.stringify({ label: 'ckpt', seed: 1000, visuals: 'nominal', split: 'in', episode, success, ...extra });
  const rows = R.parseJsonl([row(0, false), row(1, true), row(0, true), row(0, true, { assist: true }), '{"half'].join('\n'));
  const [s] = R.so101Scores(rows);
  assert.deepEqual([s.learned.ok, s.learned.n], [2, 2], 'a rerun of episode 0 replaces it');
  assert.deepEqual([s.assisted.ok, s.assisted.n], [1, 1]);
  assert.deepEqual(R.so101Scores([]), [], 'nothing run stays empty, not zero');
});

test('G1 rows split by seed range and count cubes', () => {
  const out = R.g1Scores([
    { model: 'human', seed: 9000, success: true, cubes_correct: 3, cubes_present: 3 },
    { model: 'human', seed: 22000, success: false, cubes_correct: 1, cubes_present: 2 },
  ]);
  assert.equal(out.length, 2);
  assert.match(out[1].split, /held-out/);
  assert.equal(out[1].learned.cubes, 1);
  assert.equal(out[0].assisted, null);
});

test('G1 assisted and disturbed rows never replace learned results', () => {
  const row = (task, success, outcome) => ({ model: 'human', seed: 9000, task, success, outcome });
  const out = R.g1Scores([row('groot_sort', true), row('assisted_groot_sort', false, 'failure'),
    row('groot_sort_disturbed', false)]);
  assert.equal(out.length, 2);
  assert.deepEqual([out[0].learned.ok, out[0].learned.n, out[0].assisted.ok, out[0].assisted.n], [1, 1, 0, 1]);
  assert.match(out[1].name, /disturbed/);
});

test('rounds csv, JOURNEY table, log line and directory listing', () => {
  assert.equal(R.parseCsv('round,in\r\nfinal0,7\r\n')[0].in, '7');
  const t = R.mdTable('## A\n| x |\n|---|\n| 1 |\n## Failures and more\n\n| What | Did |\n|---|---|\n| `a` |  |\n', 'Failures');
  assert.deepEqual(t, { head: ['What', 'Did'], rows: [['a', '']] });
  assert.equal(R.mdTable('## Other', 'Failures'), null);
  assert.equal(R.lastLine('LOOP one\nLOOP two\rnoise 5%\n', 'LOOP '), 'LOOP two');
  assert.deepEqual(R.parseListing('<a href="../">..</a><a href="ep00.mp4">x</a><a href="r0/">r0</a>'), ['ep00.mp4', 'r0']);
});

test('only allowlisted repo files are served: no recordings, no traversal, no symlink escape', (t) => {
  const repo = fs.mkdtempSync(path.join(os.tmpdir(), 'cr-repo-'));
  t.after(() => fs.rmSync(repo, { recursive: true, force: true }));
  for (const f of ['data/raw/clip.mp4', 'data/so101/eval_results.jsonl', 'data/g1/run1/eval/human/videos/a.mp4']) {
    fs.mkdirSync(path.dirname(path.join(repo, f)), { recursive: true });
    fs.writeFileSync(path.join(repo, f), 'x');
  }
  let symlinkCreated = true;
  try {
    fs.symlinkSync(path.join(repo, 'data/raw/clip.mp4'), path.join(repo, 'data/g1/run1/eval/human/videos/b.mp4'));
  } catch (error) {
    if (!['EPERM', 'EACCES', 'ENOSYS'].includes(error.code)) throw error;
    symlinkCreated = false;
    t.diagnostic('symlink escape sub-check skipped: this Windows account cannot create symlinks');
  }
  assert.ok(resolveRepo(repo, 'data/so101/eval_results.jsonl').file);
  assert.deepEqual(resolveRepo(repo, 'data/g1/run1/eval/human/videos/').dir, symlinkCreated ? ['a.mp4', 'b.mp4'] : ['a.mp4']);
  assert.equal(resolveRepo(repo, 'data/so101/loop/rounds.csv').status, 404);
  for (const bad of ['data/raw/clip.mp4', 'data/raw', '', '/etc/passwd', '../x', 'data/g1/run1/eval/human/videos/../../../../../raw/clip.mp4']) {
    assert.equal(resolveRepo(repo, bad).status, 403, bad);
  }
  if (symlinkCreated) assert.equal(resolveRepo(repo, 'data/g1/run1/eval/human/videos/b.mp4').status, 403);
});
