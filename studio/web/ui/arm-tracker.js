// One MediaPipe tracker for the arm pages: arm-tracker.js?pose or arm-tracker.js?hand. Two of these run side by side, so
// the arm never waits for the slower finger tracker. In: {time, frame}. Out: {ready}, then {time, result}, or {error}.
// Classic worker: MediaPipe 0.10.21 loads its wasm with importScripts. The human-arm page keeps desk-arm-tracker.js.
const MP = new URL('../../node_modules/@mediapipe/tasks-vision/', location);
const MODELS = new URL('../assets/models/', location);
const TRACKER_PARAMS = new URLSearchParams(location.search);
const HAND = TRACKER_PARAMS.has('hand');
const STABLE = !TRACKER_PARAMS.has('raw');

async function boot() {
  const reply = await fetch(new URL('vision_bundle.cjs', MP));
  if (!reply.ok) throw new Error('the MediaPipe library is missing');
  const lib = {}; // the app serves .cjs as plain text, which importScripts refuses
  self.takeVision = (fill) => fill(lib);
  self.importScripts(URL.createObjectURL(new Blob(['takeVision((exports) => {', await reply.text(), '\n})'], { type: 'text/javascript' })));
  const files = await lib.FilesetResolver.forVisionTasks(new URL('wasm', MP).href);
  // measured on an i7-8665U: body lite 54 ms on the CPU, 67 on its graphics chip; so the chip is left to the fingers
  const make = async (delegate) => {
    const options = (model) => ({ baseOptions: { modelAssetPath: new URL(model, MODELS).href, delegate }, runningMode: 'VIDEO',
      ...(STABLE ? { minTrackingConfidence: 0.6,
        ...(HAND ? { minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.6 }
          : { minPoseDetectionConfidence: 0.6, minPosePresenceConfidence: 0.6 }) } : {}) });
    const made = HAND ? await lib.HandLandmarker.createFromOptions(files, { ...options('hand_landmarker.task'), numHands: 2 })
      : await lib.PoseLandmarker.createFromOptions(files, { ...options('pose_landmarker_lite.task'), numPoses: 1 });
    made.detectForVideo(new ImageData(64, 64), 0); // VIDEO mode uses MediaPipe's temporal tracking/smoothing graph
    return made;
  };
  const tracker = await (HAND ? make('GPU').catch(() => make('CPU')) : make('CPU'));
  postMessage({ ready: true });
  return tracker;
}

const fail = (err) => postMessage({ error: err.message || String(err) });
const loading = boot();
loading.catch(fail);
onmessage = ({ data: { time, frame } }) => loading.then((tracker) => {
  try {
    const { landmarks, worldLandmarks, handedness } = tracker.detectForVideo(frame, time);
    postMessage({ time, result: { landmarks, worldLandmarks, handedness } });
  } finally {
    frame.close();
  }
}).catch(fail);
