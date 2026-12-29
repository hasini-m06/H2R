'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { resolveRepo } = require('../app/repo-files.js');

const repo = path.resolve(__dirname, '../..');
const html = fs.readFileSync(path.join(repo, 'studio/web/workspaces.html'), 'utf8');
const script = fs.readFileSync(path.join(repo, 'studio/web/ui/workspaces.js'), 'utf8');
const nav = fs.readFileSync(path.join(repo, 'studio/web/ui/nav.js'), 'utf8');
const main = fs.readFileSync(path.join(repo, 'studio/app/main.js'), 'utf8');
const pages = fs.readdirSync(path.join(repo, 'studio/web')).filter((name) => name.endsWith('.html'));

test('overview and shared sidebar route to existing workspaces without opening sensors', () => {
  for (const token of ['Human Motion', 'Vision + LiDAR', 'Pick &amp; Sort', 'Dataset', 'Training', 'Evaluation', 'Rollouts']) {
    assert.ok(html.includes(token), `overview includes ${token}`);
  }
  for (const token of ["'human-arm'", "'h2r'", "'dataset'", "'simulation'"]) {
    assert.ok(nav.includes(token), `shared navigation includes ${token}`);
  }
  for (const destination of ['human-arm.html', 'h2r.html', 'h2r.html?workspace=pick-sort', 'dataset.html', 'results.html#h-status',
    'results.html#h-scores', 'simulation.html']) {
    assert.ok(html.includes(`href="${destination}"`), `overview links to ${destination}`);
  }
  assert.match(nav, /a\.href = `\$\{page\}\.html`/);
  assert.match(html, /href="simulation\.html"[^>]*><span class="d-icon"[^>]*>▷<\/span><strong>Rollouts<\/strong>/);
  assert.doesNotMatch(script, /new WebSocket|new EventSource|getUserMedia|phone\/stream|\/ws(?:['"`])/);
  assert.match(main, /workspaces: 'app:\/\/code-red\/web\/workspaces\.html'/);
  assert.match(main, /win\.loadURL\(PAGES\.simulator\)/);
  assert.match(main, /if \(permission === 'serial'\) return \/\^app:/);
});

test('every existing Studio page mounts the same responsive shell', () => {
  for (const name of pages) {
    const page = fs.readFileSync(path.join(repo, 'studio/web', name), 'utf8');
    assert.match(page, /<script src="ui\/nav\.js"><\/script>/, `${name} mounts the shared shell`);
  }
  assert.match(nav, /flex-wrap:wrap/);
  assert.doesNotMatch(nav, /position:fixed/);
});

test('workspace evidence adapter exposes only the selected read-only evidence paths', () => {
  assert.equal(resolveRepo(repo, 'docs/evidence/README.md').status, undefined);
  const training = resolveRepo(repo, 'docs/evidence/g1_humanoid/training/gr00t_vram_trials');
  assert.ok(Array.isArray(training.dir));
  assert.equal(resolveRepo(repo, 'hardware/arm/pi/mimic_arm.py').status, 403);
  assert.equal(resolveRepo(repo, 'docs/evidence/g1_humanoid/training/gr00t_vram_trials/../../../../../../hardware/arm/pi/mimic_arm.py').status, 403);
});
