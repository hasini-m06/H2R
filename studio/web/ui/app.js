// CODE RED simulation page controller: live episode loop, 100-episode batch, exports.
(function () {
  const CR = globalThis.CR;
  const $ = (id) => document.getElementById(id);
  const DT = 1 / CR.world.SIM_HZ;
  const MAX_STEPS_PER_FRAME = 240;
  const BATCH_SIZE = 100;
  const EPISODES_PER_TICK = 4;
  const D = CR.runner.DEFAULTS;
  const scale = (k) => ({ perceptionNoise: D.perceptionNoise * k, calibrationBias: D.calibrationBias * k, policyResidual: D.policyResidual * k });
  const PRESETS = { zero: scale(0), nominal: scale(1), degraded: scale(2), stress: scale(3) };

  const state = { editing: false, draft: null, start: null, ep: null, running: false, speed: 1, acc: 0, logged: 0, batch: null, viewer: null, recorder: null };

  const options = () => ({ ...PRESETS[$('preset').value], instruction: $('instruction').value.trim() || CR.runner.DEFAULT_INSTRUCTION,
    includeFourthCube: CR.cubeMode.includeFourthCube });
  const seedValue = () => {
    const n = Number.parseInt($('seed').value, 10);
    return Number.isFinite(n) ? n >>> 0 : 1847;
  };

  function download(name, blob) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // opts defaults to the current UI settings; batch-row replays pass the batch's own settings.
  function startEpisode(seed, opts = options()) {
    if (!CR.baseDrive.atHome(base)) { updateBaseHint('Return the base first (press R): sorting needs the robot at its start position.'); return; }
    if (state.recorder && state.recorder.state === 'recording') state.recorder.stop();
    state.ep = CR.runner.createEpisode(seed, opts);
    state.start = [seed, opts];
    setEditing(false);
    const layoutLabel = opts.layout ? `layout: judge's · seed ${seed}` : `layout: seed ${seed}`;
    $('m-layout').textContent = opts.includeFourthCube
      ? `${layoutLabel} · cube-04 + lime bin · simulator positions`
      : layoutLabel;
    state.running = true;
    state.acc = 0;
    state.logged = 0;
    $('log').replaceChildren();
    state.drag = null;
    $('plan').textContent = state.ep.plan.join(' → ');
    $('outcome').textContent = 'RUNNING';
    $('outcome').className = 'pill';
  }

  function appendEvents(ep) {
    const log = $('log');
    for (; state.logged < ep.events.length; state.logged++) {
      const e = ep.events[state.logged];
      const row = document.createElement('div');
      row.className = 'ev ev-' + e.type;
      row.textContent = `${e.t.toFixed(2)}s  ${e.type.padEnd(9)} ${e.color || ''} ${e.arm ? '(' + e.arm + ')' : ''} ${e.reason || e.kind || ''}`;
      log.append(row);
    }
    log.scrollTop = log.scrollHeight;
  }

  // Edit mode shows an unstepped preview: nothing that would run or disturb it is clickable.
  function setEditing(on) {
    state.editing = on;
    for (const id of ['bump', 'throwBack', 'move', 'pause']) $(id).disabled = on;
    $('layout-fields').hidden = $('layout-errors').hidden = !on;
    if (state.viewer) state.viewer.showZone(on);
  }

  function updateScore(ep) {
    const s = CR.interact.score(ep);
    const judged = s.cubes.filter((c) => c.byJudge).length;
    $('m-placed').textContent = `${s.sorted} / ${s.total}${judged ? ` (${judged} by judge)` : ''}`;
    $('m-drops').textContent = s.drops;
    $('m-retries').textContent = s.retries;
    $('labels').textContent = ep.done ? s.cubes.map((c) => `${c.color}: ${c.label || (c.byJudge ? 'sorted (by judge)' : 'sorted')}`).join(' · ') : '';
  }

  function updateMetrics(ep) {
    const m = ep.lastCall && ep.lastCall.meta;
    $('m-time').textContent = ep.world.t.toFixed(2) + ' s';
    $('m-calls').textContent = ep.policyCalls;
    $('m-lat').textContent = m ? m.latencyMs.toFixed(2) + ' ms' : '—';
    $('m-phase').textContent = m ? m.phase : '—';
    // the default camera faces the robot, so its left hand is on the right of the screen
    $('m-task').textContent = m && m.task ? `${m.task.color} · robot's ${m.task.arm} hand (${m.task.arm === 'left' ? 'right' : 'left'} of screen, glowing)` : '—';
    updateScore(ep);
  }

  // Observation2D: what the mock policy was handed, drawn in head-camera pixel space.
  function drawObservation(ep) {
    const cv = $('obs2d'), g = cv.getContext('2d');
    g.fillStyle = '#0b100f';
    g.fillRect(0, 0, cv.width, cv.height);
    if (!ep.lastObs) return;
    const sx = cv.width / 640, sy = cv.height / 480, css = { red: '#ff6b5e', blue: '#5f9dff', yellow: '#f2cf5b' };
    for (const d of ep.lastObs['video.ego_view'].detections) {
      const [u, v] = d.uv, s = d.kind === 'bin' ? 26 : 12;
      g.strokeStyle = g.fillStyle = css[d.color];
      if (d.kind === 'bin') g.strokeRect(u * sx - s / 2, v * sy - s / 2, s, s);
      else g.fillRect(u * sx - s / 2, v * sy - s / 2, s, s);
      g.font = '10px monospace';
      g.fillText(`${d.kind}:${d.color}`, u * sx + s / 2 + 3, v * sy + 3);
    }
  }

  // Run a disturbance; if it reopened a finished episode, restart the loop and the status pill.
  function disturb(fn) {
    const ep = state.ep;
    if (!ep || state.editing) return;
    const wasDone = ep.done;
    if (fn(ep) && wasDone && !ep.done) {
      state.running = true;
      state.acc = 0;
      $('outcome').textContent = 'RUNNING';
      $('outcome').className = 'pill';
    }
  }

  function finishEpisode(ep) {
    state.running = false;
    const r = CR.runner.result(ep);
    if (!r.success) $('bump').disabled = $('throwBack').disabled = $('move').disabled = true; // a failed episode can't be revived
    $('outcome').textContent = r.success ? 'SUCCESS' : 'FAIL · ' + r.failure;
    $('outcome').className = 'pill ' + (r.success ? 'ok' : 'bad');
    state.exportSource = 'episode';
    const rec = state.recorder;
    if (rec) setTimeout(() => rec.state === 'recording' && rec.stop(), 250);
  }

  // Keyboard base drive: W/A/S/D move the G1 body, R returns it home. Ignored while typing. Sorting pauses while away.
  const base = { x: 0, z: 0 }, held = new Set();
  function updateBaseHint(note) {
    const el = $('base-hint');
    const away = !CR.baseDrive.atHome(base) && state.ep && !state.ep.done;
    if (el) el.textContent = note || (away ? 'Base away: sorting is paused. Press R to return home.'
      : `Base x ${base.x.toFixed(2)} m · z ${base.z.toFixed(2)} m · W/A/S/D move the robot · R returns it home`);
  }
  function setBase(x, z) {
    base.x = x; base.z = z;
    if (state.viewer) state.viewer.setBase(x, z);
    updateBaseHint();
  }
  const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
  addEventListener('keydown', (e) => {
    if (typing(e)) return;
    if (CR.baseDrive.KEYS[e.code]) { held.add(e.code); e.preventDefault(); return; }
    if (e.code === CR.baseDrive.RESET_KEY && !e.repeat) setBase(0, 0);
  });
  addEventListener('keyup', (e) => held.delete(e.code));
  addEventListener('blur', () => held.clear());

  function frame(now) {
    requestAnimationFrame(frame);
    const ep = state.ep;
    const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
    if (state.viewer && held.size) {
      const next = CR.baseDrive.step(base, held, dt);
      if (next.x !== base.x || next.z !== base.z) setBase(next.x, next.z);
    }
    state.last = now;
    if (ep && state.running && CR.baseDrive.atHome(base)) { // physics only ever runs with the robot at its start position
      state.acc += dt * state.speed;
      let n = 0;
      while (state.acc >= DT && !ep.done && n++ < MAX_STEPS_PER_FRAME) {
        CR.runner.stepEpisode(ep);
        CR.interact.score(ep); // every step: a miss is charged to the cube the policy is after right then
        state.acc -= DT;
      }
      if (ep.done) finishEpisode(ep);
    }
    if (ep && state.editing) {
      if (state.viewer) state.viewer.sync(ep);
    } else if (ep) {
      appendEvents(ep);
      updateMetrics(ep);
      drawObservation(ep);
      if (state.viewer) state.viewer.sync(ep);
    }
    if (state.viewer) state.viewer.render();
  }

  function renderBatch(batch) {
    const s = batch.summary;
    $('b-rate').textContent = (s.successRate * 100).toFixed(0) + '%';
    $('b-obj').textContent = (s.objectSuccessRate * 100).toFixed(1) + '%';
    $('b-time').textContent = s.meanSimTime.toFixed(1) + ' s';
    $('b-miss').textContent = s.meanGraspMisses.toFixed(2);
    $('b-lat').textContent = s.meanLatencyMs.toFixed(2) + ' ms';
    $('b-fail').textContent = Object.entries(s.failures).map(([k, v]) => `${k}: ${v}`).join(', ') || 'none';
    const body = $('episodes');
    body.replaceChildren(...batch.episodes.map((e) => {
      const tr = document.createElement('tr');
      const cells = [e.seed, e.success ? 'PASS' : 'FAIL', Object.values(e.perObject).filter(Boolean).length + '/' + Object.keys(e.perObject).length, e.simTime.toFixed(1), e.policyCalls, e.misses, e.failure || ''];
      for (const c of cells) tr.append(Object.assign(document.createElement('td'), { textContent: c }));
      tr.className = e.success ? '' : 'fail';
      tr.title = 'Replay this seed live';
      tr.onclick = () => startEpisode(e.seed, state.batch.opts);
      return tr;
    }));
  }

  function runBatch() {
    const seedBase = seedValue(), opts = options(), episodes = [];
    $('batch').disabled = true;
    const tick = () => {
      for (let i = 0; i < EPISODES_PER_TICK && episodes.length < BATCH_SIZE; i++) episodes.push(CR.runner.runEpisode(seedBase + episodes.length, opts));
      $('b-progress').textContent = `${episodes.length} / ${BATCH_SIZE}`;
      if (episodes.length < BATCH_SIZE) return setTimeout(tick, 0);
      state.batch = { episodes, summary: CR.runner.summarize(episodes), seedBase, opts };
      state.exportSource = 'batch';
      renderBatch(state.batch);
      $('batch').disabled = false;
    };
    tick();
  }

  function exportManifest() {
    let b = state.exportSource === 'batch' ? state.batch : null;
    if (state.exportSource === 'episode' && state.ep && state.ep.done) {
      const r = CR.runner.result(state.ep);
      b = { episodes: [r], summary: CR.runner.summarize([r]), seedBase: r.seed, opts: state.ep.opts };
    }
    if (!b) return;
    const m = CR.runner.manifest(b, b.seedBase, b.opts);
    download(`code-red-manifest-${b.seedBase}.json`, new Blob([JSON.stringify(m, null, 2)], { type: 'application/json' }));
  }

  function recordEpisode() {
    if (!state.viewer || !window.MediaRecorder || state.recorder) return;
    const chunks = [], seed = seedValue();
    let rec;
    try {
      rec = new MediaRecorder(state.viewer.canvas.captureStream(30), { mimeType: 'video/webm' });
    } catch (err) {
      $('record').textContent = 'WebM recording not supported here: ' + err.message;
      return;
    }
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      state.recorder = null;
      $('record').textContent = 'Record episode (WebM)';
      download(`code-red-episode-${seed}.webm`, new Blob(chunks, { type: 'video/webm' }));
    };
    startEpisode(seed); // before rec.start(): startEpisode stops any active recording
    rec.start();
    state.recorder = rec;
    $('record').textContent = 'Recording… (stops at episode end)';
  }

  const fmt = (v) => +v.toFixed(4);

  // Rebuild the preview from the draft: a new world, so the viewer redraws the bins too.
  function preview() {
    const [seed] = state.start;
    state.ep = CR.runner.createEpisode(seed, { ...options(), layout: CR.layout.toRunner(state.draft) });
    showDraft();
  }

  function showDraft() {
    const d = state.draft, errors = CR.layout.validate(d, CR.cubeMode.includeFourthCube);
    d.cubes.forEach(([color, x, z]) => {
      for (const [axis, v] of [['x', x], ['z', z]]) if (document.activeElement !== $(`${axis}-${color}`)) $(`${axis}-${color}`).value = fmt(v);
    });
    d.bins.forEach((color, i) => ($(`bin-${i}`).value = color));
    $('layout-errors').replaceChildren(...errors.map((m) => Object.assign(document.createElement('li'), { textContent: m })));
    $('layout-apply').disabled = $('layout-export').disabled = errors.length > 0;
  }

  function editLayout() {
    if (state.recorder && state.recorder.state === 'recording') state.recorder.stop();
    state.draft = state.draft || CR.layout.fromWorld(CR.world.makeWorld(seedValue(), { includeFourthCube: CR.cubeMode.includeFourthCube }), CR.cubeMode.includeFourthCube);
    state.start = [seedValue(), state.start[1]];
    state.running = false;
    state.drag = null;
    setEditing(true);
    $('outcome').textContent = 'EDITING LAYOUT';
    $('outcome').className = 'pill';
    for (const id of ['m-placed', 'm-time', 'm-drops', 'm-retries', 'm-calls', 'm-lat']) $(id).textContent = '—';
    $('labels').textContent = '';
    $('m-phase').textContent = $('m-task').textContent = '—';
    $('m-layout').textContent = 'layout: editing';
    preview();
  }

  function setCube(color, axis, value) {
    const cube = state.draft.cubes.find((c) => c[0] === color);
    cube[axis === 'x' ? 1 : 2] = value;
  }

  function bindLayout() {
    for (const color of [...CR.world.COLORS, ...CR.world.OPTIONAL_COLORS]) {
      const row = Object.assign(document.createElement('div'), { className: 'row' });
      if (color === 'lime') { row.dataset.fourthCube = 'true'; row.hidden = !CR.cubeMode.includeFourthCube; }
      row.append(Object.assign(document.createElement('label'), { textContent: color }));
      for (const axis of ['x', 'z']) {
        const input = Object.assign(document.createElement('input'), { id: `${axis}-${color}`, type: 'number', step: '0.005', ariaLabel: `${color} cube ${axis}` });
        input.onchange = () => {
          setCube(color, axis, Number.parseFloat(input.value) || 0);
          preview();
        };
        row.append(input);
      }
      $('layout-cubes').append(row);
    }
    [...CR.world.BIN.xs, CR.world.BIN.xs4[3]].forEach((x, i) => {
      const select = Object.assign(document.createElement('select'), { id: `bin-${i}`, ariaLabel: `bin colour at x ${x}` });
      select.append(...[...CR.world.COLORS, ...CR.world.OPTIONAL_COLORS].map((c) => new Option(c)));
      if (i === 3) { select.dataset.fourthCube = 'true'; select.hidden = !CR.cubeMode.includeFourthCube; }
      select.onchange = () => {
        state.draft.bins[i] = select.value;
        preview();
      };
      $('layout-bins').append(select);
    });
    $('layout-edit').onclick = editLayout;
    // the judge's layout goes to this one episode only: never into options(), which the batch uses
    $('layout-apply').onclick = () => startEpisode(seedValue(), { ...options(), layout: CR.layout.toRunner(state.draft) });
    $('layout-export').onclick = () => download('judge_layout.json', new Blob([JSON.stringify(CR.layout.toFile(state.draft, CR.cubeMode.includeFourthCube), null, 1)], { type: 'application/json' }));
  }

  // Visual variation, mirrored as isaac/sim/record_front.py flags.
  function applyLook() {
    const light = Number($('light').value), shade = Number($('shade').value), hex = $('table').value;
    const table = hex === $('table').defaultValue ? null : [1, 3, 5].map((i) => +(Number.parseInt(hex.slice(i, i + 2), 16) / 255).toFixed(3));
    if (state.viewer) state.viewer.setLook({ light, shade, table });
    $('light-val').textContent = light.toFixed(2) + '×';
    $('shade-val').textContent = shade.toFixed(2) + '×';
    const flags = `--light ${light}${table ? ` --table-color ${table.join(' ')}` : ''} --cube-shade ${shade}`;
    $('flags').textContent = flags;
    $('command').textContent = `cd isaac/sim && DEMO_LAYOUTS=/path/to/judge_layout.json "$PY" record_front.py --seeds ${CR.layout.SEED} ${CR.layout.SEED} ${flags}`;
  }

  // Drag any free cube in the 3D view: pointermove calls moveCube, pointerup drops it.
  function bindDrag() {
    const cv = state.viewer.canvas, v = state.viewer;
    cv.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || !e.isPrimary) return; // right/middle buttons stay with OrbitControls
      const ep = state.ep, i = ep ? v.pickCube(e.clientX, e.clientY) : -1;
      if (i < 0 || !state.editing && ep.done && !ep.success) return;
      const color = ep.world.cubes[i].color, p = v.tablePoint(e.clientX, e.clientY);
      if (!p || !state.editing && !CR.interact.moveCube(ep, color, p)) return; // robot-held cube: refused, orbit stays on
      state.drag = color;
      v.setOrbit(false);
      e.stopImmediatePropagation(); // OrbitControls never sees a cube grab, so the camera doesn't swing
      cv.setPointerCapture(e.pointerId);
    }, { capture: true });
    cv.addEventListener('pointermove', (e) => {
      const p = state.drag && v.tablePoint(e.clientX, e.clientY);
      if (!p) return;
      if (!state.editing) return CR.interact.moveCube(state.ep, state.drag, p);
      // layout editing places the cube exactly where it is put: no lift, no physics
      const pos = state.ep.world.cubes.find((c) => c.color === state.drag).pos;
      pos.x = fmt(p.x);
      pos.z = fmt(p.z);
      setCube(state.drag, 'x', pos.x);
      setCube(state.drag, 'z', pos.z);
      showDraft();
    });
    const end = () => {
      v.setOrbit(true); // always, so orbit can't stay off if an episode restarted mid-drag
      if (!state.drag) return;
      const color = state.drag;
      state.drag = null;
      disturb((ep) => CR.interact.dropCube(ep, color));
    };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
  }

  function bind() {
    window.addEventListener('cr-cube-mode-change', () => {
      state.draft = null;
      const [seed, previousOptions] = state.start || [seedValue(), options()];
      startEpisode(seed, { ...previousOptions, includeFourthCube: CR.cubeMode.includeFourthCube });
      document.querySelectorAll('[data-fourth-cube]').forEach((element) => { element.hidden = !CR.cubeMode.includeFourthCube; });
    });
    $('bump').onclick = () => disturb((ep) => CR.interact.bumpGrasp(ep));
    $('throwBack').onclick = () => disturb((ep) => CR.interact.throwBack(ep));
    $('move').onclick = () => disturb((ep) => CR.interact.nudgeCube(ep));
    for (const id of ['light', 'shade', 'table']) $(id).oninput = applyLook;
    $('reset').onclick = () => {
      for (const id of ['light', 'shade', 'table']) $(id).value = $(id).defaultValue;
      applyLook();
      startEpisode(...state.start); // cubes back where this episode began
    };
    bindLayout();
    $('run').onclick = () => startEpisode(seedValue());
    $('new-layout').onclick = () => {
      const seed = (state.ep?.seed ?? seedValue()) + 1;
      state.draft = null;
      $('seed').value = seed;
      startEpisode(seed, options());
    };
    $('pause').onclick = () => state.ep && !state.ep.done && (state.running = !state.running);
    $('speed').onchange = (e) => (state.speed = Number(e.target.value));
    $('batch').onclick = runBatch;
    $('export').onclick = exportManifest;
    $('record').onclick = recordEpisode;
    $('show-coordinates').onchange = (event) => {
      if (state.viewer) state.viewer.setCoordinateLabelsVisible(event.target.checked);
    };
    $('instruction').value = CR.runner.DEFAULT_INSTRUCTION;
    $('policy-card').textContent = CR.groot.MODEL_CARD.disclaimer;
  }

  async function boot() {
    bind();
    try {
      state.viewer = await CR.viewer.init($('viewport'));
      state.viewer.setCoordinateLabelsVisible($('show-coordinates').checked);
      bindDrag();
      applyLook();
    } catch (err) {
      applyLook(); // the Isaac flags still apply without a 3D view
      const msg = Object.assign(document.createElement('p'), { textContent: '3D view unavailable (Three.js CDN or WebGL not available). Live sim, batch and exports still work. ' + err.message });
      $('viewport').append(msg);
      $('record').disabled = true;
    }
    startEpisode(seedValue());
    requestAnimationFrame(frame);
  }
  boot();
})();
