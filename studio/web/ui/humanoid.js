// Humanoid control page: W/A/S/D drive the G1 body through CR.baseDrive. Walking waits for the official controller
// (core/humanoid-control.js); until then this is a body slide and the page says so.
(function () {
  const CR = globalThis.CR;
  const base = { x: 0, z: 0 }, held = new Set();
  const $ = (id) => document.getElementById(id);
  let viewer = null, last = 0;

  function showStatus() {
    const away = CR.baseDrive.atHome(base) ? '' : ' · away from start';
    $('hc-status').textContent = `x ${base.x.toFixed(2)} m · z ${base.z.toFixed(2)} m${away} · ${CR.humanoidControl.status()}`;
  }
  function setBase(x, z) {
    base.x = x; base.z = z;
    if (viewer) viewer.setBase(x, z);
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

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - (last || now)) / 1000);
    last = now;
    if (viewer && held.size) {
      const next = CR.baseDrive.step(base, held, dt);
      if (next.x !== base.x || next.z !== base.z) setBase(next.x, next.z);
    }
    if (viewer && walk && playing) playWalk(now);
    if (viewer) viewer.render();
  }

  // Camera frames the whole G1 standing (1.3 m tall) with the sort table behind it.
  // Kinematic playback of the retargeted human walk (joint angles only, root not applied; see assets/walks/walk-soma-g1.json).
  let walk = null, playing = false, t0 = 0;
  const btn = $('hc-play');
  fetch('assets/walks/walk-soma-g1.json').then((r) => r.json()).then((w) => {
    walk = w; btn.disabled = false;
  }).catch((err) => { btn.textContent = 'Walk data failed to load'; console.error(err); });
  btn.disabled = true;
  btn.addEventListener('click', () => {
    playing = !playing;
    btn.textContent = playing ? 'Stop walk playback' : 'Play human walk (kinematic)';
    if (playing) t0 = performance.now();
    else if (viewer) viewer.setPose(CR.g1.stanceQ());
  });
  function playWalk(now) {
    const i = Math.max(0, Math.floor(((performance.now() - t0) / 1000) * walk.fps)) % walk.frames.length;
    const q = {};
    walk.joints.forEach((name, k) => { q[name] = walk.frames[i][k]; });
    viewer.setPose(q);
  }

  CR.viewer.init($('viewport'), { camera: [0, 1.25, 3.4], target: [0, 0.7, 0.2] }).then((v) => {
    viewer = v;
    showStatus();
    requestAnimationFrame(frame);
  }).catch((err) => {
    $('hc-status').textContent = 'Viewer failed to start: ' + err.message;
    console.error(err);
  });
})();
