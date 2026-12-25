// Human arm page: webcam -> MediaPipe Pose (shoulders, elbows, wrists) + Hand (pinch) -> CR.teleop retargeting
// -> teleop policy -> the normal physics episode with the G1. The runner queue is cleared every sim step,
// so the robot always chases your latest arm pose (one 60 Hz step of control lag).
import { openCamera, cameraError } from './camera.js';
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '../../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';

const TP = CR.teleop, RN = CR.runner, W = CR.world, R = CR.robot;
const MP = '../node_modules/@mediapipe/tasks-vision/wasm';
const DT = 1 / W.SIM_HZ, MAX_STEPS_PER_FRAME = 8, CALIBRATE_S = 3, TELEOP_MAX_TIME = 1e6;
const ARM_BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const MIN_VIS = 0.5;

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), g2 = overlay.getContext('2d');
const state = {
  body: TP.createBody(),
  poseLm: null, handLm: null, lastTime: -1, world: null, image: null,
  calib: TP.defaultCalib(), policy: null, ep: null, seed: 7001, viewer: null, acc: 0, last: 0,
  pilot: null, doing: null, said: '', pinched: { left: false, right: false }, spaceGrip: false, restartAt: 0,
  h2rTargetEnabled: false, h2rLastSent: 0,
};

const H2R_API = 'http://127.0.0.1:8000';

CR.humanArm = state; // read-only handle so a test harness can check what the page is tracking

const setStatus = (msg) => ($('status').textContent = msg);

function newEpisode() {
  state.policy = TP.createTeleopPolicy();
  state.ep = RN.createEpisode(state.seed, { policy: state.policy, maxTime: TELEOP_MAX_TIME });
  state.pilot = TP.createPilot();
  state.doing = null;
  state.spaceGrip = false;
  state.restartAt = 0;
  state.acc = 0;
}

// ---- tracking ----
const pinchOf = (lm) => Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y) / Math.max(1e-6, Math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y));

// Which arm drives each robot arm this frame: the full pose arm when the elbow is inside the picture (the robot
// copies both segments), else the hand detector (works when the camera sees only head, shoulders and hands), else rest.
function drive(world, image, hands) {
  const byHand = TP.assignHands(image, hands.landmarks), size = { w: video.videoWidth || 640, h: video.videoHeight || 480 };
  state.source = {};
  if ($('mode').value === 'table') {
    // one hand (your right if both are up) moves the robot hand over the table
    const side = byHand.right ? 'right' : byHand.left ? 'left' : null, p = side && TP.tableTarget(image, byHand[side], size);
    if (side) {
      state.pilot.track('table', side, p, state.ep.world.t); // your right hand drives the robot's right arm, over the whole table
      state.pinched[side] = TP.gripFrom(pinchOf(byHand[side]), state.pinched[side]);
    }
    state.source.table = p ? `your ${side} hand` : null;
    state.ep.armHint = null;
    $('m-left').textContent = state.source.table ? 'table control' : 'hand not in view';
    $('m-right').textContent = state.source.table || '—';
    return;
  }
  for (const side of R.ARMS) {
    const hand = byHand[side];
    state.pinched[side] = TP.gripFrom(hand ? pinchOf(hand) : null, state.pinched[side]);
    const seen = TP.armVisible(image, side);
    if (seen) state.calib = TP.refineLength(state.calib, world, side);
    const fromHand = hand && TP.handTarget(image, hand, side, size, state.calib);
    state.source[side] = seen ? 'arm' : fromHand ? 'hand' : null;
    const raw = seen ? TP.retargetArm(world, state.calib, side) : fromHand || null;
    state.pilot.track('mimic', side, raw, state.ep.world.t);
    const hint = seen && TP.armHint(world, side), prev = state.ep.armHint && state.ep.armHint[side];
    // a hidden arm drops its hint, so the G1 render relaxes to its normal posture
    state.ep.armHint = { ...state.ep.armHint, [side]: hint ? (prev ? { upper: TP.smooth(prev.upper, hint.upper), fore: TP.smooth(prev.fore, hint.fore) } : hint) : null };
  }
  const label = (side) => (!state.source[side] ? 'not in view' : `following ${state.source[side]}${state.doing && state.doing[side].grip ? ' · CLOSED' : ''}`);
  $('m-left').textContent = label('left');
  $('m-right').textContent = label('right');
}

function drawPose(image) {
  overlay.width = video.videoWidth || 640;
  overlay.height = video.videoHeight || 480;
  g2.clearRect(0, 0, overlay.width, overlay.height);
  if (!image) return;
  const w = overlay.width, h = overlay.height, vis = (i) => (image[i].visibility ?? 1) >= MIN_VIS;
  g2.lineWidth = 4;
  for (const [a, b] of ARM_BONES) {
    if (!vis(a) || !vis(b)) continue;
    g2.strokeStyle = a === 11 || a === 13 || b === 15 ? '#5ee6e6' : '#b8f56c'; // person's left = cyan, right = lime
    g2.beginPath(); g2.moveTo(image[a].x * w, image[a].y * h); g2.lineTo(image[b].x * w, image[b].y * h); g2.stroke();
  }
  for (const i of [11, 12, 13, 14, 15, 16]) if (vis(i)) { g2.fillStyle = '#ffffff'; g2.beginPath(); g2.arc(image[i].x * w, image[i].y * h, 7, 0, 7); g2.fill(); }
}

function trackLoop() {
  requestAnimationFrame(trackLoop); // first, so one bad frame cannot end tracking
  if (state.poseLm && video.readyState >= 2 && video.currentTime !== state.lastTime) {
    state.lastTime = video.currentTime;
    const now = performance.now();
    let pose, hands;
    try {
      [pose, hands] = [state.poseLm.detectForVideo(video, now), state.handLm.detectForVideo(video, now)];
    } catch (err) {
      console.error(err);
      return setStatus('Tracking failed on this frame: ' + err.message);
    }
    state.image = pose.landmarks[0] || null;
    state.world = pose.worldLandmarks[0] ? state.body(pose.worldLandmarks[0], state.image, { w: video.videoWidth, h: video.videoHeight }) : null; // your arms relative to your torso
    drawPose(state.image);
    const hips = state.image && [23, 24].every((i) => (state.image[i].visibility ?? 1) >= MIN_VIS && state.image[i].y < 1);
    $('m-track').textContent = !state.world ? 'no body' : hips ? 'body' : 'body, hips guessed';
    if (state.world) drive(state.world, state.image, hands);
    sendH2rObservation(pose, hands, now);
  }
}

function sendH2rObservation(pose, hands, now) {
  if (!$('h2r-target').checked || !state.h2rTargetEnabled || now - state.h2rLastSent < 100) return;
  const worldWrist = pose.worldLandmarks?.[0]?.[16];
  const wrist = pose.landmarks?.[0]?.[16];
  if (!worldWrist || !wrist) return;
  const byHand = TP.assignHands(pose.landmarks[0], hands.landmarks);
  const right = byHand.right;
  let clutch = true;
  if (right) {
    const palm = Math.max(.025, Math.hypot(right[9].x - right[0].x, right[9].y - right[0].y));
    const distance = (a) => Math.hypot(right[a].x - right[0].x, right[a].y - right[0].y);
    const curl = ([8, 12, 16, 20].reduce((sum, tip) => sum + distance(tip), 0)) / (4 * palm);
    clutch = curl < 1.35;
  }
  const left = byHand.left;
  const gripperClosed = Boolean(left && pinchOf(left) < .38);
  state.h2rLastSent = now;
  fetch(`${H2R_API}/api/teleop/observation`, {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ wrist: [worldWrist.x, worldWrist.y, worldWrist.z], confidence: wrist.visibility ?? 0,
      clutch, gripper_closed: gripperClosed, timestamp: Date.now() / 1000 }),
  }).catch(() => { if ($('h2r-target').checked) $('h2r-status').textContent = 'H2R API unavailable'; });
}

async function checkH2rTarget() {
  if (!$('h2r-target').checked) {
    state.h2rTargetEnabled = false;
    $('h2r-status').textContent = 'H2R target bridge off';
    return;
  }
  try {
    const response = await fetch(`${H2R_API}/api/status`, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    state.h2rTargetEnabled = Boolean(data.teleop_enabled && !data.estop);
    $('h2r-status').textContent = state.h2rTargetEnabled
      ? 'H2R simulation target bridge active · hardware disabled'
      : data.estop ? 'H2R software E-stop is latched' : 'Enable target preview in H2R workspace first';
  } catch {
    state.h2rTargetEnabled = false;
    $('h2r-status').textContent = 'H2R API unavailable';
  }
}

// ---- simulation ----
// Every sim step: grab assist on = the hand is guided onto a nearby cube / over its bin and grips by itself;
// off = your pinch (or Space) closes the hand.
function commandArms(ep) {
  const pinched = Object.fromEntries(R.ARMS.map((side) => [side, state.pinched[side] || state.spaceGrip]));
  state.doing = state.pilot.command(ep, state.policy, { mode: $('mode').value, assist: $('assist').checked, pinched });
  ep.targets = $('assist').checked ? R.ARMS.map((side) => state.doing[side]).filter((d) => d.cube).map((d) => ({ color: d.cube, bin: d.stage === 'carry' || d.stage === 'bin' })) : [];
}

const SAY = {
  over: (c, d) => (d.unsure ? `Marked: the ${c} cube, with another close by. Hold still to take it, or move sideways toward the other one.` : `Near the ${c} cube. Hold still over it and the robot picks it up.`),
  down: (c) => `Going down for the ${c} cube.`,
  grip: (c) => `Closing on the ${c} cube.`,
  lift: (c) => `Got the ${c} cube. Lifting it.`,
  carry: (c) => `Holding the ${c} cube. Move toward the marked ${c} bin.`,
  bin: (c) => `Letting the ${c} cube go over its bin.`,
};
function sayAssist() {
  const text = !$('assist').checked ? 'Grab assist is off: pinch (or Space) to grab, open to let go.'
    : R.ARMS.map((side) => state.doing[side]).filter((d) => SAY[d.stage] && d.cube).map((d) => SAY[d.stage](d.cube, d)).join(' ') || 'Move your hand toward a cube.';
  if (text !== state.said) $('m-assist').textContent = state.said = text; // only on change, so screen readers are not flooded
}

function simLoop(now) {
  requestAnimationFrame(simLoop);
  const dt = Math.min(0.1, (now - (state.last || now)) / 1000);
  state.last = now;
  const ep = state.ep;
  if (ep && !ep.done) {
    state.acc += dt;
    for (let n = 0; state.acc >= DT && !ep.done && n < MAX_STEPS_PER_FRAME; n++) {
      commandArms(ep);
      ep.queue = []; // re-read the operator's latest target every step
      RN.stepEpisode(ep);
      state.acc -= DT;
    }
    if (state.doing) sayAssist();
    const sorted = ep.world.cubes.filter((c) => W.cubeInBin(ep.world, c)).length;
    $('m-sorted').textContent = `${sorted} / ${ep.world.cubes.length}`;
    if (ep.done) {
      setStatus(ep.success ? 'All cubes sorted! A new layout starts in 3 s.' : `Episode ended (${ep.failure}). A new layout starts in 3 s.`);
      state.restartAt = now + 3000;
    }
  } else if (ep && ep.done && state.restartAt && now >= state.restartAt) {
    state.restartAt = 0;
    state.seed += 1;
    newEpisode();
    setStatus('New layout. Go!');
  }
  if (state.viewer && ep) state.viewer.sync(ep);
  if (state.viewer) state.viewer.render();
}

// ---- controls ----
async function useWebcam() {
  let cam;
  $('webcam').disabled = true;
  try {
    if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
    cam = await openCamera();
    video.srcObject = cam.stream;
    await video.play();
  } catch (err) {
    return setStatus(cameraError(err));
  } finally {
    $('webcam').disabled = false;
  }
  cam.stream.getVideoTracks()[0].onended = () => { $('m-track').textContent = 'no camera'; setStatus('The webcam stopped (unplugged or access removed). Press Use webcam to start it again.'); };
  $('calibrate').disabled = false;
  setStatus(`Webcam on (${cam.label}). Move your arms: the robot copies them. Sit back so your elbows and hands are in the picture. Calibrate (optional) measures your arm length.`);
}

function calibrate() {
  let left = CALIBRATE_S;
  $('calibrate').disabled = true;
  setStatus('Hold still with both arms in view (shoulders, elbows, wrists)…');
  const tick = () => {
    $('countdown').textContent = left > 0 ? String(left) : '';
    if (left-- > 0) return setTimeout(tick, 1000);
    $('calibrate').disabled = false;
    try {
      state.calib = TP.calibrate(state.world || []);
      setStatus('Calibrated. The robot arm copies where your hand is relative to your shoulder: reach forward and down to the cubes. Pinch to grab, open to release.');
    } catch (err) {
      setStatus(err.message.replace('calibrate: ', 'Calibration failed: ') + '. Make sure both arms are in view and try again.');
    }
  };
  tick();
}

function bind() {
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || e.target.closest('button, input, select')) return;
    e.preventDefault();
    state.spaceGrip = !state.spaceGrip;
  });
  // a mouse click gives the focus back, so the next Space grips instead of pressing the button again; keyboard use keeps it
  const onClick = (id, run) => ($(id).onclick = (e) => { if (e.detail) e.currentTarget.blur(); run(); });
  for (const id of ['assist', 'mode']) $(id).onchange = () => $(id).blur();
  onClick('webcam', useWebcam);
  onClick('calibrate', calibrate);
  onClick('layout', () => { state.seed += 1; newEpisode(); setStatus('New layout. Go!'); });
  $('h2r-target').addEventListener('change', checkH2rTarget);
  window.setInterval(checkH2rTarget, 1000);
}

async function boot() {
  bind();
  newEpisode();
  try {
    state.viewer = await CR.viewer.init($('sim'), { camera: [0, 1.68, 0.02], target: [0, 0.75, 0.3] }); // from above its head, looking the way it does: nothing hides the cubes, and left/right match your mirrored webcam
  } catch (err) {
    setStatus('3D view unavailable: ' + err.message);
  }
  requestAnimationFrame(simLoop);
  try {
    const fileset = await FilesetResolver.forVisionTasks(MP);
    [state.poseLm, state.handLm] = await Promise.all([
      PoseLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: 'assets/models/pose_landmarker_full.task', delegate: 'CPU' }, runningMode: 'VIDEO', numPoses: 1 }),
      HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: 'assets/models/hand_landmarker.task', delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2 }),
    ]);
  } catch (err) {
    return setStatus('Could not load the tracking models: ' + err.message);
  }
  trackLoop();
}

boot();
