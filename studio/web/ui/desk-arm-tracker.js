// Worker that runs the two MediaPipe trackers, so that a slow frame never stops the 3D view or the USB commands.
// In: {time, frame: ImageBitmap}. Out: {ready: 'GPU' | 'CPU'} once, then {time, pose, hand} per frame, or {error}.
// Classic worker: MediaPipe 0.10.21 loads its wasm with importScripts, which module workers do not have.
const MP = new URL('../../node_modules/@mediapipe/tasks-vision/', location);
const MODELS = new URL('../assets/models/', location);
let vision = null, pose = null, hand = null, delegate = '', frames = 0;

async function loadLibrary() {
  const reply = await fetch(new URL('vision_bundle.cjs', MP));
  if (!reply.ok) throw new Error('the MediaPipe library is missing');
  // The app serves .cjs as plain text, which importScripts refuses, so hand it over as a script.
  const lib = {};
  self.takeVision = (fill) => fill(lib);
  self.importScripts(URL.createObjectURL(new Blob(['takeVision((exports) => {', await reply.text(), '\n})'], { type: 'text/javascript' })));
  return lib;
}

async function start(kind) {
  const { FilesetResolver, HandLandmarker, PoseLandmarker } = vision;
  const files = await FilesetResolver.forVisionTasks(new URL('wasm', MP).href);
  const options = (model) => ({ baseOptions: { modelAssetPath: new URL(model, MODELS).href, delegate: kind }, runningMode: 'VIDEO' });
  pose = await PoseLandmarker.createFromOptions(files, { ...options('pose_landmarker_full.task'), numPoses: 1 });
  hand = await HandLandmarker.createFromOptions(files, { ...options('hand_landmarker.task'), numHands: 2 });
  const blank = new ImageData(64, 64); // a graphics chip that cannot do it fails here, not on your first frame
  pose.detectForVideo(blank, 0);
  hand.detectForVideo(blank, 0);
  delegate = kind;
}

async function boot() {
  vision = await loadLibrary();
  try {
    await start('GPU');
  } catch {
    await start('CPU');
  }
  postMessage({ ready: delegate });
}

const plain = ({ landmarks, worldLandmarks }) => ({ landmarks, worldLandmarks });

async function track({ frame, time }) {
  const detect = () => {
    // The CPU is about three times slower: look at the fingers on every second frame only (the gripper just keeps its angle).
    const fingers = delegate === 'GPU' || frames++ % 2 === 0;
    return { time, pose: plain(pose.detectForVideo(frame, time)), hand: fingers ? plain(hand.detectForVideo(frame, time)) : null };
  };
  try {
    return detect();
  } catch (err) {
    if (delegate === 'CPU') throw err;
    await start('CPU'); // the graphics driver gave up in mid-use
    return detect();
  } finally {
    frame.close();
  }
}

const fail = (err) => postMessage({ error: err.message || String(err) });
const loading = boot();
loading.catch(fail);
onmessage = ({ data }) => loading.then(() => track(data)).then(postMessage, fail);
