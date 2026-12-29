const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { resolveRepo } = require('../app/repo-files.js');
const G1 = require('../web/core/g1-dashboard.js');

function csvCells(line) {
  const cells = []; let value = ''; let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') {
      if (quoted && line[i + 1] === '"') { value += '"'; i++; } else quoted = !quoted;
    } else if (c === ',' && !quoted) { cells.push(value); value = ''; } else value += c;
  }
  cells.push(value); return cells;
}

test('dashboard episodes are the top 30 unique completed sorting records in the declared order', () => {
  const root = path.resolve(__dirname, '../..');
  const source = fs.readFileSync(path.join(root, 'isaac/stats.csv'), 'utf8').trim().split(/\r?\n/);
  const headers = csvCells(source[0]);
  const records = source.slice(1).map((line) => Object.fromEntries(headers.map((h, i) => [h, csvCells(line)[i]])));
  const eligible = records.filter((r) => r.task === 'sort');
  const saved = JSON.parse(fs.readFileSync(path.join(root, 'results/dashboard/top_30.json'), 'utf8')).episodes;
  const expected = G1.rankEpisodes(eligible.map((r) => ({ task: r.task, run: r.run, seed: Number(r.seed), completed_record: true,
    cubes_correct: Number(r.cubes_correct), full_sort: r.success === 'True', completion_time_s: r.duration_s === 'not measured' ? null : Number(r.duration_s),
    drops: null, falls: null, retries: null })));
  assert.equal(expected.length, 32);
  assert.deepEqual(saved.map((e) => [e.rank, e.run, e.seed, e.cubes_correct, e.full_sort, e.completion_time_s]),
    expected.slice(0, 30).map((e) => [e.rank, e.run, e.seed, e.cubes_correct, e.full_sort, e.completion_time_s]));
  assert.equal(new Set(saved.map((e) => `${e.run}:${e.seed}`)).size, 30);
  assert.ok(saved.every((e) => e.completed_record && e.provenance.includes('not a trained policy')));
  assert.ok(saved.every((e) => e.drops === null && e.falls === null && e.retries === null));
});

test('summary aggregates match the selected records and keep unrecorded metrics unavailable', () => {
  const root = path.resolve(__dirname, '../..');
  const data = JSON.parse(fs.readFileSync(path.join(root, 'results/dashboard/top_30.json'), 'utf8')).episodes;
  const summary = JSON.parse(fs.readFileSync(path.join(root, 'results/dashboard/summary.json'), 'utf8'));
  const expected = G1.summarize(Array.from({ length: 32 }, () => ({})), data);
  assert.equal(summary.valid_episode_count, 32);
  assert.equal(summary.displayed_count, 30);
  assert.equal(summary.full_sort_count, data.filter((e) => e.full_sort).length);
  assert.equal(summary.average_cubes_correct, expected.average_cubes_correct);
  assert.equal(summary.average_completion_time_s, expected.average_completion_time_s);
  assert.deepEqual([summary.total_drops, summary.total_falls, summary.total_retries], [null, null, null]);
  assert.equal(summary.completion_time_measured_count, 16);
});

test('dashboard data is allowlisted and served without enabling other results files', () => {
  const root = path.resolve(__dirname, '../..');
  for (const file of ['results/dashboard/', 'results/dashboard/top_30.json', 'results/dashboard/summary.json', 'results/dashboard/README.md']) {
    assert.notEqual(resolveRepo(root, file).status, 403, file);
  }
  assert.equal(resolveRepo(root, 'results/dashboard/unknown.json').status, 403);
});
