// Humanoid control page. W/A/S/D drive the G1 body through CR.baseDrive. Walking waits for the official controller
// (core/humanoid-control.js). Playback replays the retargeted human walk kinematically: joints, root path and per-frame
// floor grounding. No balance control, so the robot is not claimed to stand or walk on its own.
(function () {
  const CR = globalThis.CR;
  const base = { x: 0, z: 0 }, held = new Set();
  const $ = (id) => document.getElementById(id);
  const HOME_VIEW = { pos: [0, 1.25, 3.4], target: [0, 0.7, 0.2] };
  const SIDE_VIEW = { pos: [2.1, 0.9, 0.9], target: [0, 0.65, 0.35] }; // robot's left side, so the legs are not hidden by the table
  let viewer = null, last = 0, walk = null, playing = false, t0 = 0, walkNote = '';

  function showStatus() {
    const away = CR.baseDrive.atHome(base) ? '' : ' · away from start';
    const mode = playing ? `walk playback ${walkNote} (not balanced)` : CR.humanoidControl.status();
    $('hc-status').textContent = `x ${base.x.toFixed(2)} m · z ${base.z.toFixed(2)} m${away} · ${mode}`;
  }
  function placeBody(dx = 0, dz = 0) {
    if (viewer) viewer.setBase(base.x + dx, base.z + dz);
  }
  function setBase(x, z) {
    base.x = x; base.z = z;
    placeBody();
    showStatus();
  }

  const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
  addEventListener('keydown', (e) => {
    if (typing(e)) return;
    if (CR.baseDrive.KEYS[e.code]) { held.add(e.code); e.preventDefault(); }
    else if (e.code === CR.baseDrive.RESET_KEY && !e.repeat) setBase(0, 0);
  });
  addEventListener('keyup', (e) => held.delete(e.code));
  addEventListener('blur', () => held.clear());

  // Walk playback: pose from the joint frame, body from the root path, pelvis grounded so the lowest foot touches the floor.
  const btn = $('hc-play');
  btn.disabled = true;
  fetch('assets/walks/walk-soma-g1.json').then((r) => r.json()).then((w) => {
    walk = w; btn.disabled = false;
  }).catch((err) => { btn.textContent = 'Walk data failed to load'; console.error(err); });

  function setPlaying(on) {
    playing = on;
    btn.textContent = on ? 'Stop walk playback' : 'Play human walk (kinematic)';
    viewer.setTableVisible(!on);
    viewer.setCamera(...Object.values(on ? SIDE_VIEW : HOME_VIEW));
    if (on) t0 = performance.now();
    else { viewer.setPose(CR.g1.stanceQ()); placeBody(); }
    showStatus();
  }
  btn.addEventListener('click', () => { if (viewer && walk) setPlaying(!playing); });

  function playWalk() {
    const n = walk.frames.length;
    const i = Math.max(0, Math.floor(((performance.now() - t0) / 1000) * walk.fps)) % n;
    const q = {};
    walk.joints.forEach((name, k) => { q[name] = walk.frames[i][k]; });
    viewer.setPose(q, CR.g1.groundedPelvisY(q));
    placeBody(walk.root[i][0], walk.root[i][1]);
    const note = `frame ${i + 1}/${n} · ${(i / walk.fps).toFixed(1)} s · root ${walk.root[i][1].toFixed(2)} m forward`;
    if (note !== walkNote) { walkNote = note; showStatus(); }
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - (last || now)) / 1000);
    last = now;
    if (viewer && !playing && held.size) {
      const next = CR.baseDrive.step(base, held, dt);
      if (next.x !== base.x || next.z !== base.z) setBase(next.x, next.z);
    }
    if (viewer && playing) playWalk();
    if (viewer) viewer.render();
  }

  // Camera frames the whole G1 standing (1.3 m tall) with the sort table behind it.
  CR.viewer.init($('viewport'), { camera: HOME_VIEW.pos, target: HOME_VIEW.target }).then((v) => {
    viewer = v;
    showStatus();
    requestAnimationFrame(frame);
  }).catch((err) => {
    $('hc-status').textContent = 'Viewer failed to start: ' + err.message;
    console.error(err);
  });
})();
