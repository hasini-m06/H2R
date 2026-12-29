// Humanoid control page. W/A/S/D move the G1 body through CR.baseDrive, and the recorded human gait plays while a key
// is held. The Play button replays the full walk with its root path. Both are kinematic: no balance control and no
// stability check, so this does not claim a validated walk. Walking waits for the official controller (core/humanoid-control.js).
(function () {
  const CR = globalThis.CR;
  const base = { x: 0, z: 0 }, held = new Set();
  const $ = (id) => document.getElementById(id);
  const HOME_VIEW = { pos: [0, 1.25, 3.4], target: [0, 0.7, 0.2] };
  const SIDE_VIEW = { pos: [2.1, 0.9, 0.9], target: [0, 0.65, 0.35] }; // robot's left side, so the legs are not hidden by the table
  let viewer = null, last = 0, walk = null, playing = false, moving = false, gait = 0, walkNote = '';

  // The key a physical press produces: e.code, or derived from e.key when the platform omits it.
  const keyOf = (e) => e.code || (e.key && e.key.length === 1 ? 'Key' + e.key.toUpperCase() : e.key);
  const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);

  function showStatus() {
    const away = CR.baseDrive.atHome(base) ? '' : ' · away from start';
    const mode = playing ? `walk playback ${walkNote} (not balanced)` : moving ? 'walking motion while keys are held (not balanced)' : CR.humanoidControl.status();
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

  // Camera and table follow motion: side view with the table out of the way while the robot moves, home view when idle.
  function setMoving(on) {
    moving = on;
    viewer.setTableVisible(!on);
    viewer.setCamera(...Object.values(on ? SIDE_VIEW : HOME_VIEW));
    if (!on) { viewer.setPose(CR.g1.stanceQ()); placeBody(); }
    showStatus();
  }

  addEventListener('keydown', (e) => {
    if (typing(e)) return;
    const k = keyOf(e);
    if (CR.baseDrive.KEYS[k]) { held.add(k); e.preventDefault(); }
    else if (k === CR.baseDrive.RESET_KEY && !e.repeat) { if (viewer) setBase(0, 0); }
  });
  addEventListener('keyup', (e) => held.delete(keyOf(e)));
  addEventListener('blur', () => held.clear());

  const btn = $('hc-play');
  btn.disabled = true;
  fetch('assets/walks/walk-soma-g1.json').then((r) => r.json()).then((w) => {
    walk = w; btn.disabled = false;
  }).catch((err) => { btn.textContent = 'Walk data failed to load'; console.error(err); });

  function setPlaying(on) {
    playing = on; gait = 0;
    btn.textContent = on ? 'Stop walk playback' : 'Play human walk (kinematic)';
    if (on && !moving) setMoving(true);
    else if (!on && held.size === 0 && moving) setMoving(false);
    showStatus();
  }
  btn.addEventListener('click', () => { if (viewer && walk) setPlaying(!playing); });

  // Pose the G1 from gait frame i: joints, floor-grounded pelvis, and the body placed on the base (plus the root path in playback).
  function showFrame(i, rootOffset) {
    const q = {};
    walk.joints.forEach((name, k) => { q[name] = walk.frames[i][k]; });
    viewer.setPose(q, CR.g1.groundedPelvisY(q));
    placeBody(rootOffset[0], rootOffset[1]);
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - (last || now)) / 1000);
    last = now;
    if (!viewer) return;
    const driving = held.size > 0;
    if (driving && !moving) setMoving(true);
    if (!driving && !playing && moving) setMoving(false);
    if (driving) {
      const next = CR.baseDrive.step(base, held, dt);
      if (next.x !== base.x || next.z !== base.z) { base.x = next.x; base.z = next.z; showStatus(); }
    }
    if (walk && (playing || driving)) {
      gait += dt * walk.fps; // the recorded gait advances in real time while moving
      const n = walk.frames.length, i = Math.floor(gait) % n;
      if (playing) {
        showFrame(i, walk.root[i]);
        const note = `frame ${i + 1}/${n} · ${(i / walk.fps).toFixed(1)} s · root ${walk.root[i][1].toFixed(2)} m forward`;
        if (note !== walkNote) { walkNote = note; showStatus(); }
      } else {
        showFrame(i, [0, 0]);
      }
    } else if (!moving) {
      placeBody();
    }
    viewer.render();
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
