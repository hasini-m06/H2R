// Desk arm page: webcam -> MediaPipe (in a worker) -> maths -> one command, state.angles, that goes to
//   the simulation (core/desk-arm-physics.js), which moves the 3D model and the cubes and never feeds back, and
//   for the acrylic kit only, the real arm over USB, as it is. The metal arm is simulation only until it is measured.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { openCamera, cameraError } from './camera.js';
import { connectArm } from './desk-arm-serial.js';

const D = CR.deskArm, M = CR.deskArmMetal, P = CR.deskArmPhysics;
const PROFILE_KEY = 'code-red.desk-arm.profile';
const GET_READY_S = 5, RECORD_S = 2, MIN_FRAMES = 8;
const GRIP_SMOOTHING = 0.6; // "smoothing" in robot-arm/config.json
const SEND_MS = 50; // the Nano stops moving if it hears nothing for 500 ms
const HOME_MS = 1000; // the first, full-speed move always goes to the home pose
const MAX_CATCH_UP_S = 0.1; // after a hitch the simulation loses time instead of racing to make it up
const SLOW_MS = 1500, READOUT_MS = 200;
const HEX = { red: 0xff6b5e, blue: 0x5f9dff, yellow: 0xf2cf5b }; // as in viewer.js
const HEAVY = 1 / 3, TOO_HEAVY = 0.7; // shares of stall torque: a servo held above a third of it runs hot
// Same colour on your arm and on the robot = same part.
const PARTS = [['SHOULDER', '#00a0ff'], ['ELBOW', '#00dc00'], ['HAND', '#ff7800']];

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), g2 = overlay.getContext('2d');
const metal = M.createArm(), toKit = D.createMapper(D.CONFIG);
// Sizes in metres. toAngles: [side, up, reach] -> joint angles, or null; marks: shoulder, elbow and hand, in mm on the desk.
const ARMS = {
  metal: { sim: P.createSim(metal), home: metal.HOME, joints: metal.joints, usb: false, copies: true, open: 80, toAngles: metal.toPosition,
    table: [1, 0.84], camera: [-0.3, 0.5, -0.68], lookAt: [0, 0.15, 0.08], marks: (q) => { const { shoulder, elbow, grip } = metal.points(q); return [shoulder, elbow, grip]; },
    draw: async () => (await import('./desk-arm-metal-model.js')).createMetalArm(THREE, metal) },
  kit: { sim: P, home: D.HOME, joints: D.CONFIG.joints, usb: true, copies: false, open: 60, toAngles: toKit, table: [0.7, 0.55], camera: [0, 0.42, -0.45], lookAt: [0, 0.06, 0.06], marks: P.marks,
    draw: async () => (await import('./desk-arm-model.js')).createDeskArm(THREE, D.CONFIG.arm) },
};
const JOINT_NAMES = { wrist_pitch: 'wrist tilt', wrist_roll: 'wrist turn' };
const state = {
  tracker: null, trackerReady: false, sentAt: 0, lastTime: -1, stream: null, steady: D.createFilter(), profile: D.DEFAULT_PROFILE, train: null,
  kind: 'metal', control: 'copy', keys: new Set(), keyedAt: 0, copier: M.createCopier(metal), hand: [0, 0, 0.5], angles: metal.HOME, view: null, link: null, linking: null, warned: false, homeUntil: 0, lastSend: 0,
  seed: 1, desk: ARMS.metal.sim.createDesk(1), simAt: 0, owed: 0, readoutAt: 0,
};

const used = () => ARMS[state.kind];
CR.deskArmPage = state; // read-only handle so a test harness can check what the page is doing

const setStatus = (msg) => ($('status').textContent = msg);
const setUsb = (msg) => ($('usb').textContent = 'Real arm: ' + msg);
function setTrack(text, ok = false) {
  if ($('track').textContent !== text) $('track').textContent = text; // screen readers repeat every write
  $('track').classList.toggle('ok', ok);
}

// ---- the command ----
// Every pose goes through the maths, so nothing outside the arm's limits is ever commanded.
function moveTo(hand, gripper) {
  const pose = used().toAngles(hand);
  if (!pose) return;
  const angles = { ...pose, gripper };
  if (used().usb) D.toPulses(angles, D.CONFIG); // throws if the rods would bind: the arm keeps its last pose
  state.hand = hand;
  state.angles = angles;
}

function showSliders() {
  ['side', 'up', 'reach'].forEach((name, i) => { $('s-' + name).value = state.hand[i]; });
  $('s-grip').value = state.angles.gripper;
}

function follow(seen, { time, pose, hand, size }) {
  if (seen.problem) return; // lost: hold the last pose
  const copying = state.control === 'copy';
  const point = copying ? state.copier(pose, hand, size, time / 1000) : state.steady(seen.point, time / 1000);
  if (!point) return; // only just found again, or no pose of this arm comes near
  let { gripper } = state.angles;
  if (seen.pinch !== undefined) gripper += GRIP_SMOOTHING * (D.grip(seen.pinch, state.profile) - gripper);
  if (copying) state.angles = { ...point.angles, gripper };
  else moveTo(D.toRobot(point, state.profile), gripper);
  showSliders();
}

// Forget what was tracked before: another person, another webcam, or another way of following.
function startOver() {
  state.steady = D.createFilter();
  state.copier = M.createCopier(metal);
}

// ---- keyboard ----
// Held keys walk the hand target at a slow steady rate through moveTo, the same way the sliders go.
const KEYS = { ArrowLeft: [0, -1], ArrowRight: [0, 1], KeyS: [1, -1], KeyW: [1, 1], ArrowDown: [2, -1], ArrowUp: [2, 1] }; // [side, up, reach], way
const KEY_RATE = [0.4, 0.4, 0.3], LIMITS = [[-1, 1], [-1, 1], [0, 1]]; // per second
const keysOff = () => !!state.stream || !$('warning').hidden;

// The hand target that comes nearest to the pose the arm is in now, so that the first key press does not make it jump.
function syncHand() {
  const { toAngles, home } = used(), names = Object.keys(home).filter((n) => n !== 'gripper');
  const off = (hand) => { const q = toAngles(hand); return q ? Math.max(...names.map((n) => Math.abs(q[n] - state.angles[n]))) : Infinity; };
  let least = off(state.hand);
  if (least < 0.5) return;
  const side = Math.min(1, Math.max(-1, state.angles.base / 90)); // both bases turn 90 degrees each way
  for (let up = -1; up <= 1.001; up += 0.1) for (let reach = 0; reach <= 1.001; reach += 0.05) {
    const hand = [side, Math.min(1, up), Math.min(1, reach)], d = off(hand);
    if (d < least) [state.hand, least] = [hand, d];
  }
}

function keyDown(e) {
  const on = (what) => e.target.closest?.(what);
  // a list keeps its own keys, a slider its arrows; a button or tick box only its Space
  if (keysOff() || e.ctrlKey || e.altKey || e.metaKey || on('select, textarea') || (e.code.startsWith('Arrow') && on('input[type=range]'))) return;
  if (e.code === 'Space') {
    if (on('button, input[type=checkbox]')) return;
    if (!e.repeat) { state.angles = { ...state.angles, gripper: state.angles.gripper > 20 ? 0 : used().open }; showSliders(); } // the claw only
  } else if (KEYS[e.code]) {
    if (!state.keys.size) syncHand();
    state.keys.add(e.code);
  }
  else return;
  e.preventDefault(); // no page scrolling
}

function driveKeys(now) {
  const seconds = Math.min(MAX_CATCH_UP_S, (now - (state.keyedAt || now)) / 1000);
  state.keyedAt = now;
  if (keysOff()) return state.keys.clear();
  if (!state.keys.size) return;
  const hand = [...state.hand];
  for (const key of state.keys) {
    const [i, way] = KEYS[key];
    hand[i] = Math.min(LIMITS[i][1], Math.max(LIMITS[i][0], hand[i] + way * KEY_RATE[i] * seconds));
  }
  moveTo(hand, state.angles.gripper);
  showSliders();
}

// ---- the simulated desk ----
// Assist aims at simulated cubes, which are not on the real table, so it is off while the real arm is connected.
const assisting = () => $('assist').checked && !state.link && !state.linking;

function simulate(now, command) {
  state.owed += Math.min(MAX_CATCH_UP_S, (now - (state.simAt || now)) / 1000);
  state.simAt = now;
  const { sim } = used();
  if (!assisting()) state.desk.aim = null; // a later assist starts fresh
  for (; state.owed >= P.STEP_S; state.owed -= P.STEP_S) sim.step(state.desk, assisting() ? sim.assist(state.desk, command) : command);
}

function loadWords(name) {
  const { desk } = state, load = desk.load[name], share = `${Math.round(load * 100)}% of its strength`;
  if (name === 'gripper' && desk.held) return `squeezing, ${share}`;
  if (desk.servo[name].blocked) return `blocked, pushing with ${share}`;
  if (name === 'gripper') return 'not holding anything';
  if (name === 'base' || name === 'wrist_roll') return 'carries no weight';
  return `${load < HEAVY ? 'light' : load < TOO_HEAVY ? 'heavy' : 'too heavy'} load, ${share}`;
}

function deskWords() {
  const { desk } = state, { sim } = used(), lost = sim.lost(desk);
  if (sim.sorted(desk) === desk.world.cubes.length) return 'All sorted! Press "New layout" for another go.';
  if (desk.held) return `Holding the ${desk.held.cube.color} cube. Take it over the ${desk.held.cube.color} bin and open.`;
  if (lost) return `${lost === 1 ? 'A cube is' : `${lost} cubes are`} where the claw cannot pick ${lost === 1 ? 'it' : 'them'} up. "New layout" puts them back.`;
  return 'Pick up a cube and drop it in the bin of its colour.';
}

function showDesk(now) {
  if (now - state.readoutAt < READOUT_MS) return; // steady enough to read
  state.readoutAt = now;
  const { q, world } = state.desk;
  for (const [name, value] of Object.entries(q)) {
    $('m-' + name).textContent = `${Math.round(value)}°`;
    $('l-' + name).textContent = loadWords(name);
  }
  $('m-sorted').textContent = `${used().sim.sorted(state.desk)} / ${world.cubes.length}`;
  const words = deskWords();
  if ($('desk-note').textContent !== words) $('desk-note').textContent = words;
}

function newLayout() {
  state.seed += 1;
  state.desk = used().sim.createDesk(state.seed, state.desk.q);
}

function showJoints() {
  $('joints').replaceChildren(...used().joints.map(({ name }) => {
    const tile = document.createElement('div');
    tile.className = 'metric';
    tile.append(...[['label', '', JOINT_NAMES[name] ?? name], ['b', 'm-', '—'], ['small', 'l-', '']].map(([tag, id, textContent]) => Object.assign(document.createElement(tag), { textContent, id: id && id + name })));
    return tile;
  }));
}

function chooseArm() {
  if (state.link || state.linking) return; // the list is off then; the commands of one arm must never reach the other
  state.kind = $('arm').value;
  Object.assign(state, { angles: used().home, desk: used().sim.createDesk(state.seed) });
  $('control').value = used().copies ? 'copy' : 'position';
  $('control').disabled = !used().copies;
  document.querySelectorAll('[data-arm]').forEach((el) => { el.hidden = el.dataset.arm !== state.kind; });
  showJoints();
  chooseControl();
  state.view?.show(state.kind).catch((err) => setStatus('Could not draw this arm: ' + err.message));
}

function chooseControl() {
  if (state.train) endTraining('');
  state.control = $('control').value;
  startOver();
  showRange();
  showSliders();
}

// ---- tracking ----
function drawPerson(joints) {
  const w = (overlay.width = video.videoWidth || 640), h = (overlay.height = video.videoHeight || 480);
  if (!joints) return;
  const at = joints.map((p) => [(1 - p.x) * w, p.y * h]); // mirrored here only; the maths gets the real picture
  g2.lineWidth = 3;
  g2.strokeStyle = '#ffffff';
  g2.beginPath();
  at.forEach(([x, y]) => g2.lineTo(x, y));
  g2.stroke();
  g2.font = '700 18px system-ui';
  at.forEach(([x, y], i) => {
    const [name, colour] = PARTS[i], wide = g2.measureText(name).width;
    const left = x + 14 + wide > w ? x - 14 - wide : x + 14;
    g2.fillStyle = colour;
    g2.beginPath(); g2.arc(x, y, 9, 0, 7); g2.fill();
    g2.fillStyle = '#000000cc';
    g2.fillRect(left - 4, y - 24, wide + 8, 24);
    g2.fillStyle = colour;
    g2.fillText(name, left, y - 6);
  });
}

function trackFrame(frame) {
  const { time, pose, hand } = frame, seen = D.observe(pose, hand);
  drawPerson(seen.joints);
  if (seen.problem) setTrack(`${seen.problem} (arm holding still)`);
  else setTrack('TRACKING', true);
  if (state.train) trainFrame(seen, time); // the arm holds still while you train
  else follow(seen, frame);
}

// One frame at a time: a new one is taken when the last answer is in, so the arm never follows old pictures.
function trackLoop() {
  requestAnimationFrame(trackLoop);
  if (!state.stream) return;
  const now = performance.now();
  if (state.sentAt) {
    if (now - state.sentAt > SLOW_MS) setTrack('this computer is too busy to track you (arm holding still)');
    return;
  }
  if (video.readyState < 2 || video.currentTime === state.lastTime) return;
  state.lastTime = video.currentTime;
  state.sentAt = now;
  createImageBitmap(video).then((frame) => state.tracker.postMessage({ time: now, frame }, [frame]), (err) => {
    state.sentAt = 0;
    stopWebcam('Tracking stopped: ' + err.message);
  });
}

function heard({ data }) {
  if (data.ready) {
    state.trackerReady = true;
    setStatus(state.stream ? 'Webcam on.' : 'Ready. Press "Use webcam", or move the arm with the sliders.');
    showWebcam(!!state.stream);
    trackLoop();
    return;
  }
  state.sentAt = 0;
  if (data.error && !state.trackerReady) return setStatus(`Could not load the tracking models: ${data.error}. The sliders still work; press Ctrl+R to try again.`);
  if (!state.stream) return; // the webcam was stopped while this frame was being looked at
  try {
    if (data.error) throw new Error(data.error);
    trackFrame({ ...data, size: { w: video.videoWidth, h: video.videoHeight } });
  } catch (err) {
    stopWebcam('Tracking stopped: ' + err.message);
  }
}

function startTracker() {
  state.tracker = new Worker(new URL('./desk-arm-tracker.js', import.meta.url));
  state.tracker.onmessage = heard;
  state.tracker.onerror = (e) => heard({ data: { error: e.message || 'the tracker did not start' } });
}

// ---- training ----
const beginStep = (note = '') => ({ begin: performance.now(), readings: [], note });
const middle = (values) => { const s = [...values].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const median = (readings) => (Array.isArray(readings[0]) ? readings[0].map((_, i) => middle(readings.map((r) => r[i]))) : middle(readings));

function trainFrame(seen, now) {
  const t = state.train, step = D.STEPS[t.step], left = GET_READY_S - (now - t.begin) / 1000;
  const value = seen[step.kind];
  if (left <= 0 && value !== undefined) t.readings.push(value);
  const title = `${t.step + 1}/${D.STEPS.length} ${step.title}`;
  if ($('p-title').textContent !== title) $('p-title').textContent = title;
  $('p-count').textContent = left > 0 ? Math.ceil(left) : 'HOLD STILL';
  $('p-seen').textContent = value !== undefined ? t.note : [t.note, `NOT SEEN: ${seen.problem || 'show your hand to the camera'}`].filter(Boolean).join('. ');
  // a slow computer may need longer than 2 s for enough frames: keep holding while the pose is still seen
  if (left > -RECORD_S || (value !== undefined && t.readings.length < MIN_FRAMES)) return;
  if (t.readings.length < MIN_FRAMES) {
    state.train = { ...t, ...beginStep('Could not see that clearly, trying again') };
    return;
  }
  const poses = { ...t.poses, [step.name]: median(t.readings) };
  if (t.step + 1 < D.STEPS.length) state.train = { step: t.step + 1, poses, ...beginStep() };
  else finishTraining(poses);
}

function finishTraining(poses) {
  let profile;
  try {
    profile = D.fit(poses);
  } catch (err) {
    return endTraining(`${err.message}. Nothing was changed: press "Train my range" and make those poses more different.`);
  }
  state.profile = profile;
  let message = 'Your range is saved. The arm now follows it.';
  try {
    localStorage.setItem(PROFILE_KEY, JSON.stringify(profile));
  } catch {
    message = 'Your range works now but could not be saved, so it is lost when you leave this page.';
  }
  endTraining(message);
}

function endTraining(message) {
  state.train = null;
  startOver();
  $('prompt').hidden = true;
  $('train').textContent = 'Train my range';
  showRange();
  setStatus(message);
}

function toggleTraining() {
  if (state.train) return endTraining('Training cancelled, nothing was changed.');
  state.train = { step: 0, poses: {}, ...beginStep() };
  $('p-title').textContent = 'Starting…';
  $('p-count').textContent = $('p-seen').textContent = '';
  $('prompt').hidden = false;
  $('train').textContent = 'Cancel training';
  setStatus('Follow the words over the picture. The arm holds still until you finish.');
}

// Stored text can be from an older version or edited: anything but four increasing ranges is ignored.
function loadProfile() {
  try {
    const saved = JSON.parse(localStorage.getItem(PROFILE_KEY));
    const good = Object.entries(D.DEFAULT_PROFILE).every(([name, usual]) => Array.isArray(saved[name]) && saved[name].length === usual.length
      && saved[name].every((v, i, all) => Number.isFinite(v) && (i === 0 || v > all[i - 1])));
    return good ? saved : D.DEFAULT_PROFILE;
  } catch {
    return D.DEFAULT_PROFILE;
  }
}

function showRange() {
  const trained = state.profile !== D.DEFAULT_PROFILE;
  $('reset').disabled = !trained;
  $('range').textContent = trained ? 'Range: trained on you.' : 'Range: NOT TRAINED, using a typical person.';
  if (state.control === 'copy') $('range').textContent += ' "Copy my arm" uses it for your pinch only.';
}

function resetRange() {
  if (state.train) endTraining('');
  try { localStorage.removeItem(PROFILE_KEY); } catch { /* storage is off, so nothing was saved */ }
  state.profile = D.DEFAULT_PROFILE;
  showRange();
  setStatus('Your range was removed.');
}

// ---- webcam ----
function showWebcam(on) {
  $('webcam').textContent = on ? 'Stop webcam' : 'Use webcam';
  $('train').disabled = !(on && state.trackerReady);
  $('sliders').disabled = on;
}

function stopWebcam(message) {
  if (state.train) endTraining('');
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = video.srcObject = null;
  drawPerson(null);
  setTrack('WEBCAM OFF');
  showWebcam(false);
  setStatus(message);
}

async function toggleWebcam() {
  if (state.stream) return stopWebcam('Webcam off. The sliders move the arm.');
  $('webcam').disabled = true;
  try {
    const cam = await openCamera();
    state.stream = cam.stream;
    cam.stream.getVideoTracks()[0].onended = () => stopWebcam('The webcam was disconnected. Plug it in and press "Use webcam".');
    video.srcObject = cam.stream;
    await video.play();
    startOver();
    setTrack(state.trackerReady ? 'looking for you…' : 'tracking not ready');
    showWebcam(true);
    if (state.trackerReady) setStatus(`Webcam on (${cam.label}).`);
  } catch (err) {
    stopWebcam(cameraError(err));
  } finally {
    $('webcam').disabled = false;
  }
}

// ---- real arm ----
function showLink() {
  $('connect').disabled = !!(state.link || state.linking) || !navigator.serial;
  $('disconnect').disabled = !(state.link || state.linking);
  $('assist').disabled = $('arm').disabled = !!(state.link || state.linking);
}

function askToConnect() {
  if (state.warned) return connect();
  $('warning').hidden = false;
  $('w-title').focus();
}

function answerWarning(ok) {
  $('warning').hidden = true;
  $('connect').focus();
  if (!ok) return;
  state.warned = true;
  connect();
}

async function connect() {
  if (!used().usb || state.link || state.linking) return;
  const linking = (state.linking = new AbortController());
  showLink();
  setUsb('choose the port…');
  try {
    const port = await navigator.serial.requestPort();
    setUsb('waiting for the Nano to start…');
    state.link = await connectArm(port, {
      signal: linking.signal,
      onStop: (message) => { state.link = null; showLink(); setUsb(`STOPPED. ${message}`); },
      onNote: (message) => setUsb(`connected. ${message}`),
    });
    state.homeUntil = performance.now() + HOME_MS;
    setUsb('connected. It gets the same commands as the model. Grab assist is off: the cubes are only simulated.');
  } catch (err) {
    setUsb(err.name === 'NotFoundError' ? 'not connected. No USB port was found or chosen.' : `not connected. ${err.message}`);
  }
  state.linking = null;
  showLink();
}

async function disconnect() {
  state.linking?.abort(); // connect() reports it
  if (!state.link) return;
  const { link } = state;
  state.link = null;
  showLink();
  setUsb('disconnected. It keeps holding its pose until you cut the servo power.');
  await link.close();
}

// ---- 3D view ----
async function createView(box) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x39434a); // light enough for black plates to stand out
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.8;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.4;
  // behind (-Z) and above the robot: its left and right match your mirrored picture
  const camera = new THREE.PerspectiveCamera(40, 1 / 0.6, 0.01, 10);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 0.15;
  controls.maxDistance = 1.6;
  controls.maxPolarAngle = Math.PI / 2 - 0.03; // stay above the table
  const sun = new THREE.DirectionalLight(0xfff4e8, 2.2);
  sun.position.set(0.4, 0.9, -0.3);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -0.55, right: 0.55, top: 0.55, bottom: -0.55, near: 0.1, far: 2 });
  sun.shadow.bias = -0.0005;
  const rim = new THREE.DirectionalLight(0xc9dcff, 1.1);
  rim.position.set(-0.5, 0.6, 0.7);
  const table = new THREE.Mesh(new THREE.BoxGeometry(1, 0.02, 1), new THREE.MeshStandardMaterial({ color: 0x6b5a45, roughness: 0.62 }));
  table.position.set(0, -0.01, 0.06);
  table.receiveShadow = true;
  const things = new THREE.Group();
  scene.add(sun, rim, table, new THREE.HemisphereLight(0xdfe8ff, 0x1a1f1d, 0.6), things);

  const labels = PARTS.map(([name, colour]) => {
    const el = document.createElement('div');
    el.className = 'joint';
    el.style.setProperty('--c', colour);
    el.append(document.createElement('i'), Object.assign(document.createElement('span'), { textContent: name }));
    return el;
  });
  box.append(renderer.domElement, ...labels);

  const models = {};
  let arm = null, drawn = null, cubes = [], cubeLabels = [], coordinateLabelsVisible = true;
  function makeCubeLabel(cube, side) {
    const group = new THREE.Group(), canvas = document.createElement('canvas');
    canvas.width = 240; canvas.height = 80;
    const context = canvas.getContext('2d'), texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: true, depthWrite: false, opacity: 0.82 }));
    sprite.scale.set(0.19, 0.063, 1);
    sprite.position.y = side / 2 + 0.043;
    const marker = new THREE.Mesh(new THREE.SphereGeometry(0.0035, 8, 6), new THREE.MeshBasicMaterial({ color: 0xbaf56c, depthTest: true, transparent: true, opacity: 0.75 }));
    marker.position.y = side / 2 + 0.005;
    group.add(marker, sprite);
    group.visible = coordinateLabelsVisible;
    scene.add(group);
    return { group, canvas, context, texture, color: cube.color, lastText: '' };
  }
  function updateCubeLabel(label, position) {
    label.group.position.set(...position);
    const text = `cube-${label.color}\nX ${position[0].toFixed(3)} m\nY ${position[1].toFixed(3)} m\nZ ${position[2].toFixed(3)} m`;
    if (text === label.lastText) return;
    label.lastText = text;
    const g = label.context;
    g.clearRect(0, 0, label.canvas.width, label.canvas.height);
    const lines = text.split('\n');
    g.font = 'bold 16px monospace';
    const idWidth = g.measureText(lines[0]).width;
    g.font = '13px monospace';
    const valuesWidth = Math.max(...lines.slice(1).map((line) => g.measureText(line).width));
    g.fillStyle = 'rgba(7, 12, 11, 0.42)';
    g.fillRect(0, 0, Math.ceil(Math.max(idWidth, valuesWidth) + 10), 68);
    g.shadowColor = 'rgba(0, 0, 0, 0.9)';
    g.shadowBlur = 3;
    g.fillStyle = 'rgba(186, 245, 108, 0.9)';
    g.font = 'bold 16px monospace';
    g.fillText(lines[0], 5, 18);
    g.fillStyle = 'rgba(232, 240, 233, 0.9)';
    g.font = '13px monospace';
    lines.slice(1).forEach((line, i) => g.fillText(line, 5, 36 + i * 13));
    label.texture.needsUpdate = true;
  }
  function setCoordinateLabelsVisible(on) {
    coordinateLabelsVisible = !!on;
    for (const label of cubeLabels) label.group.visible = coordinateLabelsVisible;
  }
  async function show(kind) {
    const model = (models[kind] ??= await ARMS[kind].draw());
    if (state.kind !== kind) return; // another one was chosen while this one was being built
    if (arm) scene.remove(arm.group);
    scene.add((arm = model).group);
    const { table: [w, d], camera: from, lookAt } = ARMS[kind];
    table.scale.set(w, 1, d);
    camera.position.set(...from);
    controls.target.set(...lookAt);
  }
  await show(state.kind);
  function build({ world }) {
    const { BIN } = CR.world, { SCALE, CUBE_MM } = used().sim, k = 1 / SCALE, side = CUBE_MM / 1000, outer = BIN.inner + BIN.wall, mid = BIN.inner + BIN.wall / 2;
    for (const label of cubeLabels) {
      scene.remove(label.group);
      label.group.traverse((o) => { o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.dispose(); } });
    }
    cubeLabels = [];
    things.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    things.clear();
    const add = (parent, geometry, color, x = 0, y = 0, z = 0) => {
      const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.55 }));
      mesh.position.set(x, y, z);
      mesh.castShadow = mesh.receiveShadow = true;
      parent.add(mesh);
      return mesh;
    };
    for (const bin of world.bins) {
      const g = new THREE.Group(), colour = HEX[bin.color];
      const wall = (sx, sy, sz, x, y, z) => add(g, new THREE.BoxGeometry(sx * k, sy * k, sz * k), colour, x * k, y * k, z * k);
      g.position.set(...used().sim.toMetres(bin));
      wall(outer * 2, BIN.floor, outer * 2, 0, BIN.floor / 2, 0);
      for (const s of [-1, 1]) {
        wall(BIN.wall, BIN.height, outer * 2, s * mid, BIN.height / 2, 0);
        wall(BIN.inner * 2, BIN.height, BIN.wall, 0, BIN.height / 2, s * mid);
      }
      things.add(g);
    }
    cubes = world.cubes.map((c) => {
      cubeLabels.push(makeCubeLabel(c, side));
      return add(things, new RoundedBoxGeometry(side, side, side, 3, side * 0.08), HEX[c.color]);
    });
  }
  function render(desk) {
    if (arm !== models[state.kind]) return; // still being built
    if (desk !== drawn) build(drawn = desk);
    desk.world.cubes.forEach((c, i) => {
      const position = used().sim.toMetres(c.pos);
      cubes[i].position.set(...position);
      cubes[i].quaternion.copy(c.rot);
      updateCubeLabel(cubeLabels[i], position);
    });
    const angles = desk.q;
    arm.setPose(angles);
    controls.update();
    renderer.render(scene, camera);
    used().marks(angles).forEach((mm, i) => {
      const p = new THREE.Vector3(...mm).multiplyScalar(1e-3).project(camera);
      labels[i].style.transform = `translate(${((p.x + 1) / 2) * box.clientWidth}px, ${((1 - p.y) / 2) * box.clientHeight}px)`;
    });
  }
  function resize() {
    const w = box.clientWidth, h = Math.round(w * 0.6);
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  resize();
  addEventListener('resize', resize);
  return { render, show, setCoordinateLabelsVisible };
}

function drawLoop(now) {
  requestAnimationFrame(drawLoop);
  driveKeys(now);
  const angles = now < state.homeUntil ? used().home : state.angles;
  if (state.link && used().usb && now - state.lastSend >= SEND_MS) {
    state.lastSend = now;
    state.link.send(D.frame(D.toPulses(angles, D.CONFIG)));
  }
  simulate(now, angles); // after sending: nothing in the simulation can hold a command back
  showDesk(now);
  state.view?.render(state.desk);
}

function bind() {
  $('webcam').onclick = toggleWebcam;
  $('train').onclick = toggleTraining;
  $('reset').onclick = resetRange;
  $('layout').onclick = newLayout;
  addEventListener('keydown', keyDown);
  addEventListener('keyup', (e) => state.keys.delete(e.code));
  addEventListener('blur', () => state.keys.clear());
  $('arm').onchange = chooseArm;
  $('control').onchange = chooseControl;
  $('show-coordinates').onchange = (event) => state.view?.setCoordinateLabelsVisible(event.target.checked);
  $('connect').onclick = askToConnect;
  $('disconnect').onclick = disconnect;
  $('w-go').onclick = () => answerWarning(true);
  $('w-no').onclick = () => answerWarning(false);
  $('sliders').oninput = () => moveTo(['side', 'up', 'reach'].map((n) => Number($('s-' + n).value)), Number($('s-grip').value));
}

async function boot() {
  bind();
  state.profile = loadProfile();
  chooseArm();
  showLink();
  if (!navigator.serial) setUsb('USB is not available in this browser. Use the desktop app.');
  try {
    state.view = await createView($('sim'));
    state.view.setCoordinateLabelsVisible($('show-coordinates').checked);
  } catch (err) {
    $('sim').textContent = '3D view unavailable: ' + err.message;
  }
  requestAnimationFrame(drawLoop);
  startTracker();
}

boot();
