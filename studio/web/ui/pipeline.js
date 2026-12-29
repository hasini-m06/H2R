// pipeline.html controller: clip playback + 2D overlays, 2D->3D view, gates/dataset, mock training,
// matched evaluation, and the fake GR00T executing on a held-out seed.
(function () {
  const CR = globalThis.CR, H = CR.h2r, D = CR.demo, $ = (id) => document.getElementById(id);
  const N_CLIPS = 30, UPLOAD_FPS = 10, UPLOAD_MAX_S = 30, UPLOAD_W = 320;
  const CSS = { red: '#ff6b5e', blue: '#5f9dff', yellow: '#f2cf5b', lime: '#b8f56c', skin: '#e0aa87', fid: '#e628dc' };
  const ARM_CSS = { human: '#baf56c', scripted: '#72dfe0', shuffled: '#ff7067' };
  const state = { source: null, k: 0, playing: true, acc: 0, last: 0, processed: new Map(), datasets: null, trained: null, noise: {}, exec: null, recorder: null, clicks: null, turn: 0, cursor: null };
  const views = { recon: null, robot: null };
  const off = document.createElement('canvas');

  function download(name, blob) {
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  const processedClip = (i) => {
    const key = `${CR.cubeMode.includeFourthCube ? 1 : 0}:${i}`;
    if (!state.processed.has(key)) state.processed.set(key, H.processClip(D.makeClip(i), CR.cubeMode.snapshot()));
    return state.processed.get(key);
  };

  function showSource(src) {
    if (src.kind !== 'live') state.turn++; // a source still being opened is dropped
    if (state.live && src.kind !== 'live') stopLive();
    if (state.recorder) state.recorder.stop();
    state.source = src;
    state.clicks = null;
    state.k = 0;
    state.playing = true;
    if (views.recon) views.recon.load(src.recon, src.clip);
    const r = src.recon;
    $('reconInfo').textContent = r.ok ? `fiducial reproj ${r.calibration.reprojRmsePx}px · order ${r.order.join('>')}` : r.reason;
  }

  function loadClip(i) {
    const p = processedClip(i);
    $('clipSel').value = i;
    showSource({ kind: 'synthetic', clip: p.clip, recon: p.recon, frames: p.clip.gt.length, frame: (k) => D.renderFrame(p.clip, k) });
    $('calibHint').textContent = `${p.clip.clipId} · layout ${p.clip.layout} · defects: ${Object.entries(p.clip.flags).filter(([, v]) => v).map(([k]) => k).join(', ') || 'none'}`;
  }

  // ---- 2D panel ----
  function drawOverlay(g, sx, sy, det, src) {
    if (!det) return;
    g.lineWidth = 2;
    for (const [color, c] of Object.entries(det.cubes)) {
      if (color === 'lime' && !CR.cubeMode.includeFourthCube) continue;
      if (!c) continue;
      g.strokeStyle = CSS[color];
      g.strokeRect(c[0] * sx - 9, c[1] * sy - 9, 18, 18);
      if ($('showXYZ').checked) {
        const point = src.recon?.cubes?.[color]?.track?.[state.k];
        const lines = CR.reconView.coordinateLines(color, point, null, src.kind === 'synthetic' ? 'synthetic RGB estimate' : 'RGB estimate', point?.yaw);
        const x = Math.min(g.canvas.width - 138, Math.max(4, c[0] * sx + 14)), y = Math.max(25, c[1] * sy - 30);
        g.font = 'bold 9px monospace'; const idWidth = g.measureText(lines[0]).width;
        g.font = '9px monospace'; const valuesWidth = Math.max(...lines.slice(1, 4).map((line) => g.measureText(line).width));
        g.font = '8px monospace'; const qualityWidth = g.measureText(lines[4] || 'RGB estimate').width;
        g.fillStyle = 'rgba(8,11,11,.5)'; g.fillRect(x, y, Math.min(134, Math.ceil(Math.max(idWidth, valuesWidth, qualityWidth) + 8)), color === 'lime' && CR.cubeMode.includeFourthCube ? 72 : 60);
        g.fillStyle = CSS[color]; g.font = 'bold 9px monospace'; g.fillText(lines[0], x + 4, y + 11);
        g.fillStyle = '#e8f0e9'; g.font = '9px monospace';
        g.fillText(lines[1], x + 4, y + 23); g.fillText(lines[2], x + 4, y + 35); g.fillText(lines[3], x + 4, y + 47);
        g.fillStyle = '#aab8b0'; g.font = '8px monospace'; g.fillText(lines[4] || 'RGB estimate', x + 4, y + 57, 126);
        if (color === 'lime' && CR.cubeMode.includeFourthCube) {
          g.fillStyle = '#b8f56b'; g.font = 'bold 8px monospace';
          g.fillText('Detected — Target Unverified', x + 4, y + 69, 132);
        }
      }
    }
    g.strokeStyle = CSS.fid;
    for (const f of det.fiducials) g.strokeRect(f[0] * sx - 6, f[1] * sy - 6, 12, 12);
    if (det.hand) {
      g.strokeStyle = CSS.skin;
      g.beginPath();
      g.arc(det.hand[0] * sx, det.hand[1] * sy, 12, 0, 2 * Math.PI);
      g.stroke();
    }
    const phase = src.clip && src.clip.gt[state.k] ? src.clip.gt[state.k].phase : '';
    g.fillStyle = 'rgba(8,11,11,.75)';
    g.fillRect(0, 0, 640, 22);
    g.fillStyle = '#f2d98b';
    g.font = '12px monospace';
    g.fillText(`${src.kind === 'synthetic' ? 'SYNTHETIC DEMO' : 'UPLOADED VIDEO'} · ${src.clip ? src.clip.clipId : src.name} · t=${(state.k / (src.clip ? src.clip.fps : UPLOAD_FPS)).toFixed(1)}s ${phase}`, 8, 15);
  }

  function draw2D() {
    const src = state.source;
    if (!src) return;
    if (src.kind === 'live') return drawLive();
    const img = src.frame(state.k), cv = $('cv2d'), g = cv.getContext('2d');
    off.width = img.w;
    off.height = img.h;
    off.getContext('2d').putImageData(new ImageData(img.data, img.w, img.h), 0, 0);
    cv.height = Math.round((640 * img.h) / img.w);
    g.drawImage(off, 0, 0, cv.width, cv.height);
    drawOverlay(g, cv.width / img.w, cv.height / img.h, src.recon.dets && src.recon.dets[state.k], src);
  }

  // ---- uploaded video: extract frames, auto-calibrate from magenta markers, else 4 clicks ----
  async function extractFrames(file) {
    const video = Object.assign(document.createElement('video'), { muted: true, src: URL.createObjectURL(file) });
    await new Promise((ok, fail) => Object.assign(video, { onloadedmetadata: ok, onerror: () => fail(new Error('cannot decode this video')) }));
    const w = UPLOAD_W, h = Math.round((UPLOAD_W * video.videoHeight) / video.videoWidth), c = Object.assign(document.createElement('canvas'), { width: w, height: h }), g = c.getContext('2d');
    const frames = [];
    for (let t = 0; t < Math.min(video.duration, UPLOAD_MAX_S); t += 1 / UPLOAD_FPS) {
      video.currentTime = t;
      await new Promise((ok) => (video.onseeked = ok));
      g.drawImage(video, 0, 0, w, h);
      frames.push({ w, h, data: g.getImageData(0, 0, w, h).data });
      $('calibHint').textContent = `decoding ${frames.length} frames…`;
    }
    URL.revokeObjectURL(video.src);
    return frames;
  }

  // A clip with the four magenta markers goes through the offline pipeline; any other goes through the live one.
  async function onUpload(file) {
    const turn = ++state.turn;
    let video = null;
    try {
      video = await openFile(file);
      if (turn !== state.turn) return release(video);
      if (CR.lift3d.detect(grab(video)).fiducials.length !== 4) return await startLive(video, file.name, turn);
      release(video);
      const frames = await extractFrames(file);
      if (turn !== state.turn) return;
      const intr = H.intrinsics(frames[0].w, frames[0].h, 0.8 * frames[0].w); // shortcut: assumed ~65° phone FOV; calibrate intrinsics for real use
      showSource({ kind: 'upload', name: file.name, frames: frames.length, frame: (k) => frames[k], recon: H.processFrames(frames, { fps: UPLOAD_FPS, intr, includeFourthCube: CR.cubeMode.includeFourthCube }) });
      $('calibHint').textContent = `${file.name}: ${frames.length} frames, marker pipeline.`;
    } catch (err) {
      if (video) release(video);
      if (turn === state.turn) $('calibHint').textContent = 'Could not open the recording: ' + err.message;
    }
  }

  // ---- live 2D -> 3D: webcam or recording, one frame at a time through core/live3d.js ----
  const LIVE_SIDE = 320, CORNERS = ['far-left', 'far-right', 'near-right', 'near-left'];
  const liveCanvas = document.createElement('canvas');
  const shot = Object.assign(document.createElement('canvas'), { width: 640 }); // the processed frame again, sharper, for the 3D view

  function grab(video) {
    const k = LIVE_SIDE / Math.max(video.videoWidth, video.videoHeight), w = Math.round(video.videoWidth * k), h = Math.round(video.videoHeight * k);
    if (liveCanvas.width !== w || liveCanvas.height !== h) Object.assign(liveCanvas, { width: w, height: h });
    const g = liveCanvas.getContext('2d', { willReadFrequently: true });
    g.drawImage(video, 0, 0, w, h);
    return { w, h, data: g.getImageData(0, 0, w, h).data };
  }

  async function openFile(file) {
    const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true, src: URL.createObjectURL(file) });
    await new Promise((ok, fail) => Object.assign(video, { onloadeddata: ok, onerror: () => fail(new Error('this video format cannot be decoded')) }));
    return video;
  }

  let handModel = null; // loaded once, on first use
  const loadHands = () => (handModel ||= (async () => {
    const { FilesetResolver, HandLandmarker } = await import('../../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs');
    const files = await FilesetResolver.forVisionTasks('../node_modules/@mediapipe/tasks-vision/wasm');
    return HandLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: 'assets/models/hand_landmarker.task', delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2 });
  })().catch((err) => { handModel = null; throw err; }));

  function release(video) {
    video.pause();
    if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
    else URL.revokeObjectURL(video.src);
  }

  function stopLive() {
    release(state.live.video);
    state.live = null;
    $('liveRow').hidden = $('liveLog').hidden = $('liveVerdict').hidden = $('reconLive').hidden = true;
  }

  async function startCamera() {
    $('liveCam').disabled = true;
    const { openCamera, cameraError } = await import('./camera.js'), turn = ++state.turn;
    let video = null, explain = cameraError;
    try {
      const { stream, label } = await openCamera();
      video = Object.assign(document.createElement('video'), { muted: true, playsInline: true, srcObject: stream });
      await video.play();
      stream.getVideoTracks()[0].onended = () => { if (state.live && state.live.video === video) $('calibHint').textContent = 'The camera stopped (unplugged or access removed). Press Live camera to start it again.'; };
      explain = (err) => 'Could not start tracking: ' + err.message;
      await startLive(video, label, turn);
    } catch (err) {
      if (video) release(video);
      if (turn === state.turn) $('calibHint').textContent = explain(err);
    } finally {
      $('liveCam').disabled = false;
    }
  }

  async function startLive(video, name, turn) {
    if (turn !== state.turn) return release(video);
    $('calibHint').textContent = 'loading the hand model…';
    const hands = await loadHands();
    if (turn !== state.turn) return release(video); // another source was chosen meanwhile
    if (state.live) stopLive();
    state.live = { video, name, hands, tracker: null, out: null, fps: 0, last: -1 };
    showSource({ kind: 'live', name, recon: { ok: false, reason: 'click the four corners' } });
    $('liveRow').hidden = $('liveLog').hidden = $('reconLive').hidden = false;
    askCorners();
  }

  function askCorners(problem = '') {
    const { video } = state.live;
    Object.assign(state.live, { tracker: null, out: null, final: null, states: [], whole: null });
    if (!video.srcObject) { video.pause(); video.currentTime = 0; }
    state.clicks = [];
    state.cursor = [0.5, 0.5];
    $('saveRun').disabled = $('repeatRun').disabled = $('exportTrio').disabled = true;
    $('liveLog').textContent = $('liveVerdict').textContent = '';
    if (views.recon) views.recon.load(null);
    $('calibHint').textContent = `${problem}Enter the size of a flat rectangle on the table, then click its corners as you see them: ${CORNERS.join(', ')}.`;
  }

  const onCanvasClick = (e) => addCorner(e.offsetX / $('cv2d').clientWidth, e.offsetY / $('cv2d').clientHeight);
  const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  function onCanvasKey(e) {
    if (!state.live || !state.clicks || !(ARROWS[e.key] || e.key === 'Enter')) return;
    e.preventDefault();
    if (e.key === 'Enter') return addCorner(...state.cursor);
    const step = (e.shiftKey ? 20 : 1) / 640;
    state.cursor = state.cursor.map((v, i) => Math.min(1, Math.max(0, v + ARROWS[e.key][i] * step)));
  }

  function addCorner(x, y) { // shares of the picture's width and height
    const live = state.live;
    if (!live || !state.clicks) return;
    const cm = (id) => Number($(id).value) / 100;
    state.clicks.push([x * liveCanvas.width - 0.5, y * liveCanvas.height - 0.5]);
    if (state.clicks.length < 4) return ($('calibHint').textContent = `Now the ${CORNERS[state.clicks.length]} corner.`);
    const sizes = { cube: cm('cubeCm'), zone: cm('zoneCm') }, rect = [cm('rectW'), cm('rectD')];
    if (![...rect, sizes.cube, sizes.zone].every((v) => v > 0)) return askCorners('Enter the sizes in cm first. ');
    const cal = CR.live3d.calibrate(state.clicks, rect, liveCanvas.width, liveCanvas.height);
    if (!cal) return askCorners('Those four points are not a sheet seen from above in that order. ');
    Object.assign(live, { cal, rect, sizes, tracker: CR.live3d.createTracker(cal, { ...sizes, ...CR.cubeMode.snapshot() }), started: performance.now(), times: [] });
    state.clicks = null;
    state.playing = true;
    if (views.recon) views.recon.loadLive(cal, sizes, liveCanvas.getContext('2d').getImageData(0, 0, liveCanvas.width, liveCanvas.height), shot);
    $('saveRun').disabled = $('repeatRun').disabled = false;
    $('calibHint').textContent = `Tracking. Keep the camera still. Focal length ${cal.focalSource !== 'assumed' ? 'fitted to the sheet and zones' : 'assumed: tilt the camera more to measure it'}.`;
    if (!live.video.srcObject) live.video.play();
  }

  function stepLive() {
    const live = state.live;
    if (!live) return;
    const { video, tracker } = live;
    if (tracker && !video.srcObject && !video.ended && video.paused === state.playing) state.playing ? video.play() : video.pause();
    if (tracker && video.ended && !live.whole && live.states.length) finishRecording();
    if (video.currentTime === live.last && live.img) return;
    const img = grab(video), high = Math.round((640 * img.h) / img.w);
    if (shot.height !== high) shot.height = high;
    shot.getContext('2d').drawImage(video, 0, 0, shot.width, shot.height);
    live.img = true;
    live.last = video.currentTime;
    if (live.whole) {
      live.out = live.whole.findLast((s) => s.t <= video.currentTime + 1e-3) || live.whole[0];
      if (views.recon) views.recon.setLive(live.out, tracker.calAt(live.out));
      return showLive(live.out);
    }
    if (!tracker || !state.playing) return;
    const now = performance.now(), found = live.hands.detectForVideo(video, now);
    const hands = found.landmarks.map((l, i) => ({ landmarks: l.map((p) => [p.x, p.y]), world: found.worldLandmarks[i].map((p) => [p.x, p.y, p.z]) }));
    const t = video.srcObject ? (now - live.started) / 1000 : video.currentTime;
    live.out = live.final = tracker.step(img, hands, t);
    if (!video.srcObject) live.states.push({ ...live.out, zones: { ...live.out.zones }, events: live.out.events.slice() });
    live.times.push(+t.toFixed(3));
    if (live.prev) live.fps += 0.1 * (1000 / (now - live.prev) - live.fps);
    live.prev = now;
    if (views.recon) views.recon.setLive(live.out, tracker.cal);
    showLive(live.out);
  }

  // A recording has an end, so every carry can be worked out again with its landing known. Playing it again shows that.
  function finishRecording() {
    const live = state.live;
    live.whole = live.tracker.finish(live.states);
    $('exportTrio').disabled = live.final.cameraMoved;
    if (!live.final.cameraMoved) $('calibHint').textContent = 'End of the recording. The whole of it has been worked out again; press Play to see the steadier version, or export it.';
  }

  function replayRecording() {
    state.live.video.currentTime = 0;
    state.live.video.play();
    state.playing = true;
  }

  function showLive(s) {
    if (s.cameraMoved) $('calibHint').textContent = 'The camera moved, so tracking stopped. Fix it in place and press "Click corners again".';
    const held = s.held && s.cubes[s.held];
    $('reconInfo').textContent = `${s.phase}${held ? ` ${s.held} · ${Math.round(held.pos.h * 100)} cm up (${{ size: 'from its size', held: 'hidden, estimated' }[held.source]})` : ''} · ${state.live.fps.toFixed(0)} fps`;
    const text = s.events.map((e) => `${e.t.toFixed(1).padStart(6)} s  ${e.type} ${e.color}${e.inferred ? `  (inferred: ${e.basis})` : e.basis === 'vanished at its zone' ? '  (hidden as it landed)' : ''}`).join('\n');
    if ($('liveLog').textContent !== text) $('liveLog').textContent = text;
  }

  function drawLive() {
    const cv = $('cv2d'), g = cv.getContext('2d'), { video, out, name } = state.live, w = liveCanvas.width, h = liveCanvas.height;
    const height = Math.round((640 * video.videoHeight) / video.videoWidth), k = 640 / w;
    if (cv.height !== height) cv.height = height;
    g.drawImage(video, 0, 0, cv.width, cv.height);
    g.font = '13px monospace';
    g.lineWidth = 2;
    for (const [color, c] of Object.entries(out ? out.cubes : {})) {
      g.strokeStyle = g.fillStyle = CSS[color];
      g.setLineDash(c.stale ? [4, 4] : []);
      const [u, v] = c.stale ? CR.lift3d.projectPoint(state.live.tracker.calAt(out), c.pos.x, c.pos.z, c.pos.h) : c.uv; // hidden: where it is guessed to be
      g.strokeRect(u * k - 14, v * k - 14, 28, 28);
      g.fillText(`${color} ${c.state}${c.stale ? ' (guessed)' : ''}`, u * k + 18, v * k + 4);
      if ($('showXYZ').checked) {
        const lines = CR.reconView.coordinateLines(color, c.pos, c.pos.sd, c.stale ? 'RGB estimate · hidden' : c.source === 'table' ? 'RGB/table estimate' : 'RGB estimate', c.yaw);
        const x = Math.min(cv.width - 138, Math.max(4, u * k + 18)), y = Math.max(25, v * k - 27);
        g.font = 'bold 9px monospace'; const idWidth = g.measureText(lines[0]).width;
        g.font = '9px monospace'; const valuesWidth = Math.max(...lines.slice(1, 4).map((line) => g.measureText(line).width));
        g.font = '8px monospace'; const qualityWidth = g.measureText(lines[4] || 'RGB estimate').width;
        g.fillStyle = 'rgba(8,11,11,.5)'; g.fillRect(x, y, Math.min(134, Math.ceil(Math.max(idWidth, valuesWidth, qualityWidth) + 8)), color === 'lime' && CR.cubeMode.includeFourthCube ? 72 : 60);
        g.fillStyle = CSS[color]; g.font = 'bold 9px monospace'; g.fillText(lines[0], x + 4, y + 11);
        g.fillStyle = '#e8f0e9'; g.font = '9px monospace';
        g.fillText(lines[1], x + 4, y + 23); g.fillText(lines[2], x + 4, y + 35); g.fillText(lines[3], x + 4, y + 47);
        g.fillStyle = '#aab8b0'; g.font = '8px monospace'; g.fillText(lines[4] || 'RGB estimate', x + 4, y + 57, 126);
        if (color === 'lime' && CR.cubeMode.includeFourthCube) {
          g.fillStyle = '#b8f56b'; g.font = 'bold 8px monospace';
          g.fillText('Detected — Target Unverified', x + 4, y + 69, 132);
        }
      }
    }
    g.setLineDash([]);
    g.fillStyle = CSS.fid;
    (state.clicks || []).forEach(([u, v], i) => { g.beginPath(); g.arc(u * k, v * (h ? cv.height / h : k), 4, 0, 7); g.fill(); g.fillText(String(i + 1), u * k + 8, v * k); });
    if (state.clicks && document.activeElement === cv) { // keyboard cross
      const [x, y] = [state.cursor[0] * cv.width, state.cursor[1] * cv.height];
      g.strokeStyle = '#ffffff';
      g.beginPath(); g.moveTo(x - 14, y); g.lineTo(x + 14, y); g.moveTo(x, y - 14); g.lineTo(x, y + 14); g.stroke();
    }
    g.fillStyle = 'rgba(8,11,11,.75)';
    g.fillRect(0, 0, 640, 22);
    g.fillStyle = CSS.lime;
    g.fillText(`${video.srcObject ? 'LIVE CAMERA' : 'RECORDING'} · real 2D → 3D · ${name}`, 8, 15);
  }

  function saveRun() {
    const { name, rect, sizes, tracker, final, whole, times } = state.live, { cal } = tracker, r = (v) => +v.toFixed(4);
    const path = (color, c) => (whole ? whole.filter((s) => s.cubes[color]?.state === 'carried').map(({ t, cubes: { [color]: q } }) => ({ t: r(t), x: r(q.pos.x), z: r(q.pos.z), h: r(q.pos.h), source: q.pos.source })) : c.track.map((p) => ({ t: r(p.t), x: r(p.x), z: r(p.z), h: r(p.h), source: p.source, ...(p.sd ? { sd: r(p.sd) } : {}) })));
    const cubes = Object.fromEntries(Object.entries(tracker.cubes).filter(([color]) => color !== 'lime' || CR.cubeMode.includeFourthCube).map(([color, c]) => [color, {
      id: CR.cubeMode.idFor(color), color, state: c.state, hidden_now: !!c.stale, position: c.pos,
      carried_timestamps: path(color, c).map((point) => point.t),
      target: color === 'lime' ? null : (tracker.zones[color] || null),
      target_status: color === 'lime' ? 'Detected — Target Unverified' : (tracker.zones[color] ? 'Target Verified' : 'Target Unavailable'),
      carried: path(color, c),
    }]));
    download('live-2d-3d.json', new Blob([JSON.stringify({
      source: name, configuration: CR.cubeMode.snapshot(), frame: 'metres; origin = sheet centre, x right, z toward the camera, h above the table',
      notes: ['one ordinary camera: carried heights are estimates, often several cm off', whole ? 'carried paths were worked out again over the whole recording; source "held": the cube was hidden and its place guessed' : 'times missing from a carried path: the cube was hidden', 'events with "inferred": nobody saw that move; it was worked out', 'the x, z of a placement on a zone is the zone centre'],
      camera_moved: !!(final && final.cameraMoved), seconds: times.length ? [times[0], times.at(-1)] : [], sheet_m: rect, sizes_m: sizes, focal_px: r(cal.intr.f), focal_source: cal.focalSource, zones: tracker.zones, events: tracker.events, cubes,
    }, null, 1)], { type: 'application/json' }));
  }

  // ---- a finished live run -> gates -> the simulated robot repeats it -> dataset ----
  const liveRuns = new Map(); // tracker -> episode: checking a run again replaces it; refused runs are kept, with reasons

  function repeatRun() {
    const { name, tracker, final, times, rect, sizes } = state.live, L = CR.liveEpisode;
    if (!final) return;
    const ep = L.build({ name, tracker, cameraMoved: final.cameraMoved, times: times.slice(), rect, sizes, includeFourthCube: CR.cubeMode.includeFourthCube });
    liveRuns.set(tracker, ep);
    const all = [...liveRuns.values()], ok = all.filter((e) => e.accepted).length, say = [];
    if (!ep.accepted) {
      say.push(`REFUSED: ${ep.reasons.join(', ')}. The robot does not repeat this run.`, ...ep.gates.perception.details);
      state.exec = null; // an earlier run's success must not look like this one's
      $('execStatus').textContent = 'this run was refused, so there is nothing to repeat';
    } else {
      const { changed, bins_order_ambiguous: unsure } = ep.layout, most = Math.max(...Object.values(changed.moved_m).map(([x, z]) => Math.hypot(x, z)));
      say.push(`ACCEPTED: ${ep.order.join(' > ')}. The robot repeats it in panel 09, with its own scripted motion, not a copy of your hand.`, `To fit the robot's reach, cubes were moved by up to ${(most * 100).toFixed(1)} cm.`);
      if (unsure) say.push('Two zones are almost level sideways, so which bin is left of which is a guess.');
      state.exec = CR.runner.createEpisode(0, H.replayOptions(ep.targets, ep.layout.bins.map(([c]) => c), CR.cubeMode.snapshot()));
      state.exec.label = 'your run, scripted motion · ';
    }
    const unseen = ep.gates.perception.placed_unseen;
    if (unseen.length) say.push(`Not seen landing, taken as placed because they vanished over their own zone: ${unseen.join(', ')}.`);
    if (CR.cubeMode.includeFourthCube && tracker.cubes.lime) say.push('lime · Detected — Target Unverified · excluded from sorting and success scores.');
    else if (ep.task?.left_out.length || tracker.zones.lime) say.push('The lime cube is not part of the three-cube task and was left out.');
    say.push(`${ok} of ${all.length} checked runs accepted this session.`);
    $('liveVerdict').textContent = say.join('\n');
    $('liveVerdict').hidden = $('exportRuns').disabled = false;
  }

  function exportRuns() {
    const ds = H.packageEpisodes([...liveRuns.values()], 'live_video');
    ds.meta.info.source_video = 'real'; // layout, order and times; the rows themselves are simulated
    ds.meta.info.robot_motion = CR.liveEpisode.ROBOT_MOTION;
    download('h2r-dataset-live.json', new Blob([JSON.stringify(ds)], { type: 'application/json' }));
  }

  // ---- gates, datasets ----
  function restErrMm(p) {
    if (!p.recon.ok) return '—';
    return Math.max(...p.clip.initialCubes.map((c) => {
      const r = p.recon.cubes[c.color].rest0;
      return r ? Math.hypot(r.x - c.pos.x, r.z - c.pos.z) * 1000 : Infinity;
    })).toFixed(1);
  }

  function renderGates() {
    const eps = state.datasets.human.episodes;
    $('gates').replaceChildren(...eps.map((e, i) => {
      const p = processedClip(i), tr = document.createElement('tr');
      const cells = [e.clip_id, e.accepted ? 'ACCEPT' : 'REJECT', e.reasons.join(', '), p.recon.ok ? p.recon.order.join('>') : '—', restErrMm(p), p.recon.ok ? p.recon.calibration.maxFiducialRmsPx : '—'];
      for (const c of cells) tr.append(Object.assign(document.createElement('td'), { textContent: c }));
      tr.className = e.accepted ? '' : 'rej';
      tr.onclick = () => loadClip(i);
      return tr;
    }));
  }

  function processAll() {
    $('processAll').disabled = true;
    let i = 0;
    const tick = () => {
      processedClip(i++);
      $('progress').textContent = `perception ${i}/${N_CLIPS}`;
      if (i < N_CLIPS) return setTimeout(tick, 0);
      const list = [...Array(N_CLIPS).keys()].map(processedClip);
      state.datasets = { human: H.buildDataset(list, 'human'), scripted: H.buildDataset(list, 'scripted'), shuffled: H.buildDataset(list, 'shuffled') };
      const m = state.datasets.human.meta;
      $('progress').textContent = `${m.info.total_episodes} accepted · ${m.rejected.length} rejected · ${m.info.total_frames} robot frames`;
      renderGates();
      $('processAll').disabled = false;
      $('exportDs').disabled = false;
      $('train').disabled = false;
    };
    tick();
  }

  // ---- training ----
  function drawLoss(results) {
    const cv = $('loss'), g = cv.getContext('2d'), pad = 30;
    g.fillStyle = '#0b100f';
    g.fillRect(0, 0, cv.width, cv.height);
    const maxLoss = Math.max(...Object.values(results).flatMap((r) => r.log.map((l) => l.loss)));
    g.font = '11px monospace';
    Object.entries(results).forEach(([arm, r], j) => {
      g.strokeStyle = g.fillStyle = ARM_CSS[arm];
      g.beginPath();
      r.log.forEach((l, i) => {
        const x = pad + (i / (r.log.length - 1)) * (cv.width - 2 * pad), y = cv.height - pad - (l.loss / maxLoss) * (cv.height - 2 * pad);
        if (i) g.lineTo(x, y);
        else g.moveTo(x, y);
      });
      g.stroke();
      g.fillText(`${arm}: NLL ${r.log[0].loss} → ${r.log.at(-1).loss}`, pad + 4, 16 + j * 14);
    });
    g.fillStyle = '#899690';
    g.fillText('gradient steps →', cv.width - 130, cv.height - 8);
  }

  function train() {
    state.trained = {};
    for (const src of ['human', 'scripted', 'shuffled']) state.trained[src] = H.train(state.datasets[src]);
    drawLoss(state.trained);
    $('theta').textContent = Object.entries(state.trained).map(([k, r]) => `${k.padEnd(9)} w=${r.theta.w.toFixed(1)}/m  b=${JSON.stringify(Object.fromEntries(Object.entries(r.theta.b).map(([c, v]) => [c, +v.toFixed(2)])))}  (${r.decisions} decisions, ${r.episodes} episodes)`).join('\n') + '\nw>0 = prefers the cube nearest the bin just used (nearest-first); b = colour preference.';
    $('evaluate').disabled = false;
  }

  // ---- evaluation ----
  function noiseFor(k) {
    const d = CR.runner.DEFAULTS;
    return { perceptionNoise: d.perceptionNoise * k, calibrationBias: d.calibrationBias * k, policyResidual: d.policyResidual * k };
  }

  function evaluate() {
    $('evaluate').disabled = true;
    $('diffs').textContent = 'running 4 × 30 episodes…';
    setTimeout(() => {
      state.noise = noiseFor(Number($('evalNoise').value));
      const t = state.trained, ev = H.evaluate({ base: null, human: t.human.theta, scripted: t.scripted.theta, shuffled: t.shuffled.theta }, state.noise, CR.cubeMode.snapshot());
      $('evalBody').replaceChildren(...Object.entries(ev.arms).map(([arm, a]) => {
        const s = a.summary, tr = document.createElement('tr');
        for (const c of [arm, `${s.cubesPlaced}/${s.cubeOpportunities}`, `${s.fullSuccesses}/30`, s.meanDrops, s.meanGraspMisses, s.meanSimTime, s.falls, `${Math.round(s.orderChangedVsBase * 100)}%`]) tr.append(Object.assign(document.createElement('td'), { textContent: c }));
        return tr;
      }));
      const f = (d) => `${d.mean} [${d.ci95.join(', ')}]`;
      $('diffs').textContent = `human − scripted: success ${f(ev.humanMinusControl.successPP)} pp · time ${f(ev.humanMinusControl.simTimeS)} s\nhuman − shuffled: success ${f(ev.humanMinusShuffled.successPP)} pp · time ${f(ev.humanMinusShuffled.simTimeS)} s\n95% CI, paired over seeds ${ev.seeds.join('–')}, normal approximation. Mock policy: the outcome follows from how the mock was built; a harness demo, not evidence.`;
      $('evaluate').disabled = false;
    }, 30);
  }

  // ---- fake GR00T execution ----
  function startExec() {
    const arm = $('execArm').value;
    if (arm !== 'base' && !state.trained) return ($('execStatus').textContent = 'train first (step 07)');
    const theta = arm === 'base' ? null : state.trained[arm].theta;
    state.exec = CR.runner.createEpisode(Number.parseInt($('execSeed').value, 10) >>> 0, { ...state.noise, theta, includeFourthCube: CR.cubeMode.includeFourthCube });
  }

  function stepExec(dt) {
    const ep = state.exec;
    if (!ep) return;
    for (let n = Math.round(dt * CR.world.SIM_HZ); n > 0 && !ep.done; n--) CR.runner.stepEpisode(ep);
    const order = ep.events.filter((e) => e.type === 'grasp').map((e) => e.color).filter((c, i, a) => a.indexOf(c) === i).join('>');
    const m = ep.lastCall && ep.lastCall.meta;
    $('execStatus').textContent = (ep.label || '') + (ep.done ? `${ep.success ? 'SUCCESS' : 'FAIL ' + ep.failure} · ${ep.world.t.toFixed(1)}s · order ${order}` : `${m ? m.phase : ''} · ${ep.world.t.toFixed(1)}s · order ${order}`);
    if (views.robot) views.robot.sync(ep);
  }

  // ---- side-by-side 2D->3D recording ----
  const compose = Object.assign(document.createElement('canvas'), { width: 1280, height: 480 });
  function composeFrame() {
    const g = compose.getContext('2d');
    g.fillStyle = '#080b0b';
    g.fillRect(0, 0, compose.width, 480);
    const src = $('cv2d'), k = Math.min(1, 480 / src.height); // portrait clips keep their shape
    g.drawImage(src, (640 - src.width * k) / 2, 0, src.width * k, src.height * k);
    if (views.recon) g.drawImage(views.recon.canvas, 640, 0, 640, 480);
    g.fillStyle = '#f2d98b';
    g.font = '13px monospace';
    if (!state.trio) return g.fillText(`${state.live ? 'REAL VIDEO' : 'SYNTHETIC'} · 2D input → 3D reconstruction (CODE RED H2R-SORT prototype)`, 650, 470);
    const say = (text, x, y = 470) => { g.fillStyle = 'rgba(8,11,11,.75)'; g.fillRect(x - 6, y - 15, g.measureText(text).width + 12, 21); g.fillStyle = '#f2d98b'; g.fillText(text, x, y); };
    if (state.exec && views.robot) g.drawImage(views.robot.canvas, 1280, 48, 640, 384);
    else say('This run was refused, so the robot does not repeat it.', 1290, 240);
    say('REAL VIDEO', 10);
    say('3D RECONSTRUCTION, one camera · faint or dashed = guessed', 650);
    say('SIMULATED G1 · scripted motion to the same layout, not a copy of the hand', 1290);
  }

  // Three panels: the recording, its reconstruction, and the simulated G1 repeating the layout. Stops when both are done.
  function exportTrio() {
    if (state.recorder || !state.live?.whole) return;
    repeatRun();
    compose.width = 1920;
    record();
    if (!state.recorder) return void (compose.width = 1280);
    state.trio = true;
    replayRecording();
  }

  function record() {
    if (state.recorder) return state.live && state.recorder.stop(); // a live run has no end of clip
    if (!views.recon || !window.MediaRecorder) return;
    let rec;
    try {
      rec = new MediaRecorder(compose.captureStream(20), { mimeType: 'video/webm' });
    } catch (err) {
      $('reconInfo').textContent = 'WebM recording not supported: ' + err.message;
      return;
    }
    const chunks = [], name = state.source.clip ? state.source.clip.clipId : state.source.kind;
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      state.recorder = null;
      state.trio = false;
      compose.width = 1280;
      $('record').textContent = 'Record 2D→3D side-by-side (WebM)';
      download(`h2r-2d-to-3d-${name}.webm`, new Blob(chunks, { type: 'video/webm' }));
    };
    state.k = 0;
    state.playing = true;
    rec.start();
    state.recorder = rec;
    $('record').textContent = state.live ? 'Stop recording' : 'Recording… (stops at clip end)';
  }

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
    state.last = now;
    const src = state.source;
    try {
      stepLive();
    } catch (err) { // say so instead of still claiming to track
      console.error(err);
      $('calibHint').textContent = `Tracking failed on this frame: ${err.message}. If it keeps happening, press "Click corners again".`;
    }
    if (src && src.kind !== 'live' && state.playing) {
      state.acc += dt;
      const fps = src.clip ? src.clip.fps : UPLOAD_FPS;
      while (state.acc >= 1 / fps) {
        state.acc -= 1 / fps;
        if (state.k + 1 >= src.frames) {
          if (state.recorder) state.recorder.stop();
          state.k = 0;
        } else state.k++;
      }
    }
    draw2D();
    if (views.recon) {
      if (!state.live) views.recon.setFrame(state.k);
      views.recon.render();
    }
    stepExec(dt);
    if (views.robot) views.robot.render();
    if (state.recorder) composeFrame();
    if (state.trio && state.live.video.ended && (!state.exec || state.exec.done) && state.recorder.state === 'recording') state.recorder.stop();
  }

  async function boot() {
    const updateCubeMode = (enabled) => {
      CR.cubeMode.set(enabled);
      if (state.live?.tracker) state.live.tracker.setIncludeFourthCube(enabled);
      if (state.source?.kind === 'synthetic') loadClip(Number($('clipSel').value));
      if (state.source?.kind === 'upload') {
        if (views.recon) { views.recon.load(state.source.recon, state.source.clip); views.recon.setFrame(state.k); }
        $('calibHint').textContent = enabled
          ? '4-cube mode is on. Reload this recording to include lime in RGB reconstruction; current frames were processed in 3-cube mode.'
          : '3-cube PS-2 mode. Lime is hidden; the existing recording reconstruction is unchanged.';
      }
    };
    window.addEventListener('cr-cube-mode-change', (event) => updateCubeMode(event.detail.include_fourth_cube));
    $('clipSel').replaceChildren(...[...Array(N_CLIPS).keys()].map((i) => Object.assign(document.createElement('option'), { value: i, textContent: 'clip_' + String(i).padStart(3, '0') })));
    $('clipSel').onchange = (e) => loadClip(Number(e.target.value));
    $('play').onclick = () => { if (state.live?.whole && state.live.video.ended) replayRecording(); else state.playing = !state.playing; };
    $('upload').onchange = (e) => { const file = e.target.files[0]; if (file) onUpload(file); e.target.value = ''; }; // cleared, so the same file can be chosen again
    $('cv2d').onclick = onCanvasClick;
    $('cv2d').onkeydown = onCanvasKey;
    $('liveCam').onclick = startCamera;
    $('recalib').onclick = () => state.live && askCorners();
    $('saveRun').onclick = saveRun;
    $('repeatRun').onclick = () => { repeatRun(); if (state.exec) $('robot3d').scrollIntoView({ behavior: 'smooth', block: 'center' }); };
    $('exportTrio').onclick = exportTrio;
    $('overVideo').onchange = (e) => views.recon && views.recon.lookThroughVideo(e.target.checked);
    $('showXYZ').onchange = (e) => { if (views.recon) views.recon.setShowXYZ(e.target.checked); };
    $('exportRuns').onclick = exportRuns;
    $('processAll').onclick = processAll;
    $('exportDs').onclick = () => download(`h2r-dataset-${$('dsSource').value}.json`, new Blob([JSON.stringify(state.datasets[$('dsSource').value])], { type: 'application/json' }));
    $('train').onclick = train;
    $('evaluate').onclick = evaluate;
    $('exec').onclick = startExec;
    $('record').onclick = record;
    for (const [key, id, init] of [['recon', 'recon3d', () => CR.reconView.init($('recon3d'))], ['robot', 'robot3d', () => CR.viewer.init($('robot3d'))]]) {
      try {
        views[key] = await init();
        if (key === 'recon') views.recon.setShowXYZ($('showXYZ').checked);
      } catch (err) {
        $(id).append(Object.assign(document.createElement('p'), { textContent: '3D view unavailable (Three.js CDN or WebGL): ' + err.message }));
      }
    }
    loadClip(0);
    requestAnimationFrame(frame);
  }
  boot();
})();
