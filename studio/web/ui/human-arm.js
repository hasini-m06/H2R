// Human arm page: webcam -> MediaPipe Pose (shoulders, elbows, wrists) + Hand (wrist, fingers, pinch), in a worker so the
// 3D view keeps moving -> CR.teleop retargeting -> teleop policy -> the normal physics episode with the G1. The runner
// queue is cleared every sim step, so the robot always chases your latest arm pose (one 60 Hz step of control lag).
import { openCamera, cameraError } from './camera.js';

const TP = CR.teleop, RN = CR.runner, W = CR.world, R = CR.robot;
const DT = 1 / W.SIM_HZ, MAX_STEPS_PER_FRAME = 8, CALIBRATE_S = 3, TELEOP_MAX_TIME = 1e6;
const ARM_BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const MIN_VIS = 0.5;

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), g2 = overlay.getContext('2d');
const state = {
  mimic: TP.createMimic(), tracker: null, trackerReady: false, busy: false, lastTime: -1, image: null, hands: null,
  policy: null, ep: null, seed: 7001, viewer: null, acc: 0, last: 0,
  pilot: null, doing: null, said: '', pinched: { left: false, right: false }, spaceGrip: false, restartAt: 0,
  latestHuman: null, telemetryAt: 0, telemetryInFlight: false,
};

CR.humanArm = state; // read-only handle so a test harness can check what the page is tracking

const setStatus = (msg) => ($('status').textContent = msg);

function newEpisode() {
  state.policy = TP.createTeleopPolicy();
  state.ep = RN.createEpisode(state.seed, { policy: state.policy, maxTime: TELEOP_MAX_TIME, includeFourthCube: CR.cubeMode.includeFourthCube });
  state.pilot = TP.createPilot();
  state.doing = null;
  state.spaceGrip = false;
  state.restartAt = 0;
  state.acc = 0;
}

// ---- tracking ----
const pinchOf = (lm) => Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y) / Math.max(1e-6, Math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y));

// One tracked frame: what each robot arm should do. "Copy my arms" lives in core/teleop.js (createMimic).
function drive(arms, image, size) {
  state.source = {};
  if ($('mode').value === 'table') {
    // one hand (your right if both are up) moves the robot hand over the table
    const side = arms.right.hand ? 'right' : arms.left.hand ? 'left' : null, hand = side && arms[side].hand, p = side && TP.tableTarget(image, hand, size);
    if (side) {
      state.pilot.track('table', side, p, state.ep.world.t); // your right hand drives the robot's right arm, over the whole table
      state.pinched[side] = TP.gripFrom(pinchOf(hand), state.pinched[side]);
    }
    state.source.table = p ? `your ${side} hand` : null;
    state.hints = null;
    $('m-left').textContent = state.source.table ? 'table control' : 'hand not in view';
    $('m-right').textContent = state.source.table || '—';
    return;
  }
  state.hints = {};
  for (const side of R.ARMS) {
    const { source, target, hint, hand } = arms[side];
    state.pinched[side] = TP.gripFrom(hand ? pinchOf(hand) : null, state.pinched[side]);
    state.source[side] = source;
    state.pilot.track('mimic', side, target, state.ep.world.t);
    state.hints[side] = hint; // a hidden arm has none, so the G1 render relaxes to its normal posture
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

function trackFrame({ time, pose, hand }) {
  state.hands = hand || state.hands; // on the CPU the worker looks at the hands on every second frame only
  state.image = pose.landmarks[0] || null;
  const size = { w: video.videoWidth || 640, h: video.videoHeight || 480 };
  const arms = state.mimic.track(pose.worldLandmarks[0] || null, state.image, state.hands, size, time / 1000);
  state.latestHuman = { time, arms };
  drawPose(state.image);
  const hips = state.image && [23, 24].every((i) => (state.image[i].visibility ?? 1) >= MIN_VIS && state.image[i].y < 1);
  $('m-track').textContent = !state.image ? 'no body' : hips ? 'body' : 'body, hips guessed';
  if (state.image) drive(arms, state.image, size);
}

function finitePoint(point) {
  return point && ['x', 'y', 'z'].every((axis) => Number.isFinite(Number(point[axis])))
    ? { x: Number(point.x), y: Number(point.y), z: Number(point.z) } : null;
}

function studioSpatialTelemetry(now) {
  const frame = state.latestHuman;
  const world = state.mimic.world;
  const indices = { left: { shoulder: 11, elbow: 13, wrist: 15 }, right: { shoulder: 12, elbow: 14, wrist: 16 } };
  const joints = Object.fromEntries(Object.entries(indices).map(([side, ids]) => {
    const positions = {};
    for (const [name, index] of Object.entries(ids)) {
      const image = frame?.arms && state.image?.[index];
      const position = finitePoint(world?.[index]);
      positions[name] = {
        position_m: position,
        visibility: image && Number.isFinite(Number(image.visibility)) ? Number(image.visibility) : null,
        image_normalized: image && Number.isFinite(image.x) && Number.isFinite(image.y) ? { x: image.x, y: image.y } : null,
      };
    }
    const hand = frame?.arms?.[side]?.hand?.[0];
    const visible = ['shoulder', 'elbow', 'wrist'].every((name) => positions[name].position_m && positions[name].visibility >= 0.3);
    return [side, {
      state: visible ? 'tracking' : Object.values(positions).some((joint) => joint.position_m) ? 'partial' : 'unavailable',
      confidence: visible ? Math.min(...Object.values(positions).map((joint) => joint.visibility)) : null,
      joints: positions,
      hand_image_normalized: hand && Number.isFinite(hand.x) && Number.isFinite(hand.y) ? { x: hand.x, y: hand.y } : null,
    }];
  }));
  const ep = state.ep;
  const robotArms = Object.fromEntries(R.ARMS.map((side) => {
    const q = ep?.robot?.q?.[side];
    const ee = q ? finitePoint(R.fk(side, q).ee) : null;
    const phase = state.doing?.[side] || null;
    const target = finitePoint(phase?.target);
    const ik = target ? R.ik(side, target) : null;
    return [side, {
      state: q && ee ? (ep.done ? 'episode_complete' : 'simulating') : 'unavailable',
      joint_names: ['shoulder_yaw', 'shoulder_pitch', 'elbow'],
      joint_positions_rad: q ? q.map(Number) : null,
      gripper: Number.isFinite(ep?.robot?.grip?.[side]) ? Number(ep.robot.grip[side]) : null,
      end_effector_m: ee,
      target_m: target,
      task_phase: phase?.stage || (ep.done ? 'complete' : 'idle'),
      target_cube: phase?.cube || null,
      ik: ik ? { reachable: Boolean(ik.reachable), residual_m: Number(ik.err) } : { state: 'target_unavailable', reachable: null, residual_m: null },
    }];
  }));
  return {
    schema_version: 1,
    sampled_at_utc: new Date().toISOString(),
    source_timestamp_ms: now,
    human_arm: {
      state: frame ? (frame.arms && Object.values(joints).some((arm) => arm.state === 'tracking') ? 'tracking' : 'partial') : 'unavailable',
      source: 'Code Red Studio MediaPipe webcam',
      source_timestamp_ms: frame?.time ?? null,
      coordinate_frame: { id: 'mediapipe_body_relative', units: 'm', origin: 'MediaPipe body-relative origin; axes rotated to the torso frame by the existing retargeter' },
      joints,
    },
    g1_simulation: {
      state: ep ? (ep.done ? 'episode_complete' : 'simulating') : 'unavailable',
      source: 'Code Red Studio local fixed-base G1 simulation',
      source_timestamp_s: ep?.world?.t ?? null,
      coordinate_frame: { id: 'studio_g1_fixed_base', units: 'm', axes: '+X robot-left, +Y up, +Z forward' },
      control_joint_model: 'three-joint arm abstraction used by the Studio simulation; not a physical or full 29-DoF joint report',
      task_phase: ep?.done ? 'complete' : (Object.values(robotArms).map((arm) => arm.task_phase).find((phase) => !['idle', 'rest'].includes(phase)) || 'idle'),
      arms: robotArms,
    },
  };
}

function publishSpatialTelemetry(now) {
  if (state.telemetryInFlight || now - state.telemetryAt < 250) return;
  state.telemetryAt = now;
  state.telemetryInFlight = true;
  fetch('http://127.0.0.1:8000/api/studio/spatial-telemetry', {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify(studioSpatialTelemetry(now)),
  }).catch(() => { /* status remains unavailable when the H2R API is offline */ })
    .finally(() => { state.telemetryInFlight = false; });
}

// One frame at a time: a new one is taken when the last answer is in, so the robot never follows old pictures.
function trackLoop() {
  requestAnimationFrame(trackLoop);
  if (state.busy || video.readyState < 2 || video.currentTime === state.lastTime) return;
  state.lastTime = video.currentTime;
  state.busy = true;
  const time = performance.now();
  createImageBitmap(video).then((frame) => state.tracker.postMessage({ time, frame }, [frame]), (err) => heard({ data: { error: err.message } }));
}

function heard({ data }) {
  if (data.ready) {
    state.trackerReady = true;
    return trackLoop();
  }
  state.busy = false;
  if (data.error) {
    console.error(data.error);
    return setStatus(`${state.trackerReady ? 'Tracking failed on this frame' : 'Could not load the tracking models'}: ${data.error}`);
  }
  trackFrame(data);
}

function startTracker() {
  state.tracker = new Worker(new URL('./desk-arm-tracker.js', import.meta.url));
  state.tracker.onmessage = heard;
  state.tracker.onerror = (e) => heard({ data: { error: e.message || 'the tracker did not start' } });
}

// ---- simulation ----
// Every sim step: grab assist on = the hand is guided onto a nearby cube / over its bin and grips by itself;
// off = your pinch (or Space) closes the hand.
function commandArms(ep) {
  const pinched = Object.fromEntries(R.ARMS.map((side) => [side, state.pinched[side] || state.spaceGrip]));
  state.doing = state.pilot.command(ep, state.policy, { mode: $('mode').value, assist: $('assist').checked, pinched });
  // over a cube the wrist and fingers go back to the grasp posture; everywhere else they copy yours
  ep.armHint = state.hints && TP.freeHands(state.hints, state.doing);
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
    const taskColors = CR.cubeMode.includeFourthCube ? [...W.COLORS, ...W.OPTIONAL_COLORS] : W.COLORS;
    const verifiedCubes = ep.world.cubes.filter((cube) => taskColors.includes(cube.color));
    const sorted = verifiedCubes.filter((cube) => W.cubeInBin(ep.world, cube)).length;
    $('m-sorted').textContent = `${sorted} / ${verifiedCubes.length}`;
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
  publishSpatialTelemetry(now);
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
      state.mimic.calib = TP.calibrate(state.mimic.world || []);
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
  $('show-coordinates').onchange = (event) => {
    if (state.viewer) state.viewer.setCoordinateLabelsVisible(event.target.checked);
  };
  window.addEventListener('cr-cube-mode-change', () => {
    newEpisode();
    setStatus(CR.cubeMode.includeFourthCube ? 'cube-04 added to this simulator layout · target unverified' : 'Three-cube PS-2 layout restored.');
  });
  onClick('webcam', useWebcam);
  onClick('calibrate', calibrate);
  onClick('layout', () => { state.seed += 1; newEpisode(); setStatus('New layout. Go!'); });
}

async function boot() {
  bind();
  newEpisode();
  try {
    state.viewer = await CR.viewer.init($('sim'), { camera: [0, 1.68, 0.02], target: [0, 0.75, 0.3] }); // from above its head, looking the way it does: nothing hides the cubes, and left/right match your mirrored webcam
    state.viewer.setCoordinateLabelsVisible($('show-coordinates').checked);
  } catch (err) {
    setStatus('3D view unavailable: ' + err.message);
  }
  requestAnimationFrame(simLoop);
  startTracker();
}

boot();
