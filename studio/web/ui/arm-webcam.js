// Webcam + trackers for the two arm pages. onFrame(command | null) is called for every looked-at picture.
const { armFollow } = globalThis.CR;

export function webcam(video, overlay, status, onFrame) {
  const STABLE = new URLSearchParams(location.search).get('tracking') !== 'raw';
  const follower = armFollow.createFollower({ stable: STABLE }), g = overlay.getContext('2d');
  const HAND_FRESH_MS = STABLE ? 250 : 1000; // avoid pairing a current pose with stale pinch state
  let fingers = null;

  function draw(pose) {
    const w = (overlay.width = video.videoWidth || 640), h = (overlay.height = video.videoHeight || 480);
    const at = pose?.landmarks?.[0];
    if (!at) return;
    g.strokeStyle = g.fillStyle = '#c8f169';
    g.lineWidth = 4;
    g.beginPath();
    [12, 14, 16].forEach((i) => g.lineTo((1 - at[i].x) * w, at[i].y * h));
    g.stroke();
    [12, 14, 16].forEach((i) => { g.beginPath(); g.arc((1 - at[i].x) * w, at[i].y * h, 8, 0, 7); g.fill(); });
  }

  // one picture at a time per tracker, always the newest one
  function tracker(kind, onResult, onReady = () => {}) {
    const workerUrl = new URL(`./arm-tracker.js?${kind}`, import.meta.url);
    if (!STABLE) workerUrl.searchParams.set('raw', '1');
    const worker = new Worker(workerUrl);
    let ready = false, busy = false, lastTime = -1;
    const failed = (message) => status(kind === 'pose' ? 'Tracking stopped: ' + message : 'The claw will not follow your pinch: ' + message);
    worker.onmessage = ({ data }) => {
      if (data.error) { ready = false; return failed(data.error); }
      if (data.ready) { ready = true; return onReady(); }
      busy = false;
      onResult(data);
    };
    worker.onerror = (e) => { ready = false; failed(e.message); };
    (function loop() {
      requestAnimationFrame(loop);
      if (!ready || busy || video.readyState < 2 || video.currentTime === lastTime) return;
      lastTime = video.currentTime;
      busy = true;
      const time = performance.now();
      createImageBitmap(video).then((frame) => worker.postMessage({ time, frame }, [frame]), (err) => { busy = false; status(err.message); });
    })();
  }

  status('Loading the trackers...');
  tracker('hand', (data) => { fingers = data; });
  tracker('pose', ({ time, result }) => {
    draw(result);
    const hand = fingers && time - fingers.time < HAND_FRESH_MS ? fingers.result : null;
    const command = follower(result, hand, time / 1000);
    status(command ? 'Tracking your right arm.' : 'Right arm not seen: step back a little. The arm holds still.');
    onFrame(command);
  }, () => status('Ready. Show your right shoulder, elbow and hand.'));

  async function start() {
    try {
      const videoConstraints = STABLE
        ? { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } }
        : { width: 640, height: 480 };
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: videoConstraints });
      if (STABLE) {
        const track = video.srcObject.getVideoTracks()[0];
        const capabilities = track.getCapabilities?.() || {};
        const advanced = ['focusMode', 'exposureMode', 'whiteBalanceMode']
          .filter((key) => Array.isArray(capabilities[key]) && capabilities[key].includes('continuous'))
          .map((key) => ({ [key]: ['continuous'] }));
        if (advanced.length) await track.applyConstraints({ advanced }).catch(() => {});
      }
      await video.play();
    } catch (err) {
      status('No webcam: ' + err.message);
    }
  }
  start.setNeutral = () => status(follower.setNeutral() ? 'This hand position is now straight ahead.' : 'Show your right arm first.');
  return start;
}
