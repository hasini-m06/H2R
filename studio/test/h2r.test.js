// H2R pipeline tests: 2D->3D accuracy, quality gates, dataset integrity, mock post-training, evaluation.
// Run from the code-red folder: node --test
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot', 'runner', 'raster', 'human-demo', 'lift3d', 'h2r']) require(`../web/core/${f}.js`);
const CR = globalThis.CR, H = CR.h2r, D = CR.demo;

const CLEAN = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const DEFECTS = { 14: 'LOW_CONFIDENCE', 22: 'OCCLUSION', 27: 'DROP' }; // camera bump, occluder, fumbled drop
const processed = new Map([...CLEAN, ...Object.keys(DEFECTS).map(Number)].map((i) => [i, H.processClip(D.makeClip(i))]));
const cleanList = CLEAN.map((i) => processed.get(i));

test('H2R LIVE keeps the RGB/status path and adds a separate depth image plus operator calibration controls', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const html = fs.readFileSync(path.join(__dirname, '../web/h2r.html'), 'utf8');
  const ui = fs.readFileSync(path.join(__dirname, '../web/ui/h2r-live.js'), 'utf8');
  assert.match(html, /api\/phone\/stream/);
  assert.match(html, /api\/phone\/depth-stream/);
  assert.match(html, /spatial-cal-start/);
  assert.match(html, /bin-save/);
  assert.match(ui, /\/api\/vision\/table-frame/);
  assert.match(ui, /\/api\/vision\/bins/);
  assert.equal((ui.match(/new WebSocket\(/g) || []).length, 1, 'only the existing status WebSocket is used');
});

test('Code Red demo navigation opens the workspace hub and keeps Vision + LiDAR separate', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const root = path.join(__dirname, '..');
  const app = fs.readFileSync(path.join(root, 'app/main.js'), 'utf8');
  const nav = fs.readFileSync(path.join(root, 'web/ui/nav.js'), 'utf8');
  const sim = fs.readFileSync(path.join(root, 'web/simulation.html'), 'utf8');
  assert.match(app, /win\.loadURL\(PAGES\.workspaces\)/);
  assert.match(app, /workspaces: 'app:\/\/code-red\/web\/workspaces\.html'/);
  assert.match(app, /Vision \+ LiDAR \(iPhone\)/);
  assert.match(app, /realArm: 'app:\/\/code-red\/web\/real-arm\.html'/);
  assert.match(app, /permission === 'serial'/);
  assert.match(app, /choosePort\(ports, webContents\)\.then/);
  assert.match(nav, /\['h2r', 'Vision \+ LiDAR'\]/);
  assert.match(nav, /\['real-arm', 'Real arm'\]/);
  assert.match(sim, /CODE RED simulation/);
});

test('Real arm keeps the Code Red webcam/servo flow and adds an independent iPhone RGB-D monitor', () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const root = path.join(__dirname, '..');
  const html = fs.readFileSync(path.join(root, 'web/real-arm.html'), 'utf8');
  const arm = fs.readFileSync(path.join(root, 'web/ui/real-arm.js'), 'utf8');
  const monitor = fs.readFileSync(path.join(root, 'web/ui/iphone-monitor.js'), 'utf8');
  assert.match(html, /id="video"/);
  assert.match(html, /api\/phone\/stream/);
  assert.match(html, /api\/phone\/depth-stream/);
  assert.match(html, /ui\/iphone-monitor\.js/);
  assert.match(arm, /arm\?\.wish\(command\)/);
  assert.equal((monitor.match(/new WebSocket\(/g) || []).length, 1);
  assert.doesNotMatch(monitor, /\.wish\(|\.jog\(|\/api\/servo|serial/);
});

test('calibration + lift round-trips a table point through the camera within 1 mm', () => {
  const cam = D.camera(), intr = H.intrinsics(D.IMG.w, D.IMG.h, D.IMG.f);
  const pix = D.FIDUCIALS.map((f) => cam.project({ x: f.x, y: CR.world.TABLE.top, z: f.z }).slice(0, 2));
  const cal = CR.lift3d.calibrate(H.planePts(), pix, intr);
  const p = { x: 0.17, y: CR.world.TABLE.top + 0.025, z: 0.41 };
  const [u, v] = cam.project(p);
  const q = CR.lift3d.liftPixel(cal, u, v, 0.025);
  assert.ok(Math.hypot(q.x - p.x, q.z - p.z) < 1e-3, JSON.stringify(q));
});

test('2D->3D: clean clips recover rest poses within 5 mm and the demonstrated order', () => {
  for (const { clip, recon } of cleanList) {
    assert.ok(recon.ok, clip.clipId);
    const truthOrder = [...new Set(clip.gt.filter((g) => g.held).map((g) => g.held))];
    assert.deepEqual(recon.order, truthOrder, clip.clipId);
    for (const c of clip.initialCubes) {
      const r = recon.cubes[c.color].rest0;
      assert.ok(Math.hypot(r.x - c.pos.x, r.z - c.pos.z) < 0.005, `${clip.clipId} ${c.color}`);
    }
    assert.deepEqual(recon.bins, clip.bins, clip.clipId);
  }
});

test('quality gates accept clean clips and reject each injected defect with its reason code', () => {
  for (const p of cleanList) assert.equal(H.buildEpisode(p, 'human').accepted, true, p.clip.clipId);
  for (const [i, code] of Object.entries(DEFECTS)) {
    const ep = H.buildEpisode(processed.get(Number(i)), 'human');
    assert.equal(ep.accepted, false, `clip ${i}`);
    assert.ok(ep.reasons.includes(code), `clip ${i}: ${ep.reasons}`);
  }
});

test('dataset: monotonic timestamps, 8-D state / 43-D action rows, lineage, rejected list', () => {
  const ds = H.buildDataset([...processed.values()], 'human');
  assert.equal(ds.meta.info.total_episodes, CLEAN.length);
  assert.equal(ds.meta.rejected.length, Object.keys(DEFECTS).length);
  for (const e of ds.episodes.filter((x) => x.accepted)) {
    assert.ok(e.rows.every((r, i) => i === 0 || r.timestamp > e.rows[i - 1].timestamp));
    assert.ok(e.rows.every((r) => r['observation.state'].length === 8 && r.action.length === 43 && r.episode_index === e.episode_index));
    assert.equal(e.lineage.clip_id, e.clip_id);
  }
});

test('mock post-training: human data learns nearest-first, shuffled data learns ~nothing', () => {
  const human = H.train(H.buildDataset(cleanList, 'human'));
  const shuffled = H.train(H.buildDataset(cleanList, 'shuffled'));
  assert.ok(human.theta.w > 10, `w=${human.theta.w}`);
  assert.ok(human.log.at(-1).loss < human.log[0].loss);
  assert.ok(shuffled.log.at(-1).loss > 0.7, `shuffled loss ${shuffled.log.at(-1).loss}`);
});

test('matched evaluation: scripted control reproduces the planner; human-adapted changes behaviour', () => {
  const thetaFor = (src) => H.train(H.buildDataset(cleanList, src)).theta;
  const ev = H.evaluate({ base: null, human: thetaFor('human'), scripted: thetaFor('scripted') });
  assert.equal(ev.arms.scripted.summary.orderChangedVsBase, 0);
  assert.ok(ev.arms.human.summary.orderChangedVsBase > 0.2);
  assert.equal(ev.arms.base.summary.cubeOpportunities, 90);
  assert.ok(ev.seeds[0] >= 9000, 'held-out seeds must not overlap demo layouts (5000-5009)');
});
