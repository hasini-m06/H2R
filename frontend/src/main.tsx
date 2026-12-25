import React from 'react';
import { createRoot } from 'react-dom/client';
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import './style.css';

type Cube = {
  id: string;
  colour: string;
  pixel: number[];
  bbox: number[];
  confidence: number;
  workspace_mm: { x_mm: number; y_mm: number } | null;
  world_surface_m: { x_m: number; y_m: number; z_m: number } | null;
};
type State = {
  mode: string;
  hardware_enabled: boolean;
  teleop_enabled: boolean;
  estop: boolean;
  calibration_complete: boolean;
  movement_state: string;
  target_mm: number[] | null;
  commanded_joints_deg: number[] | null;
  tracking: { state: string; confidence: number };
  camera: { state: string; calibrated?: boolean };
  cubes: Cube[];
  phone?: { connected: boolean; depth_available?: boolean; depth_used?: boolean; depth_bytes?: number; tracking?: string };
  agent?: { connected: boolean; mode?: string; hardware_commands: boolean };
};
const empty: State = {
  mode: 'simulated', hardware_enabled: false, teleop_enabled: false, estop: false,
  calibration_complete: false, movement_state: 'held', target_mm: null,
  commanded_joints_deg: null, tracking: { state: 'unavailable', confidence: 0 },
  camera: { state: 'disconnected' }, cubes: [],
};
const POSE_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

function ArmPreview({ joints }: { joints: number[] | null }) {
  const values = joints || [0, 0, 0, 0];
  const radians = values.slice(1, 4).map(value => value * Math.PI / 180);
  const scale = 0.72; const origin = { x: 150, y: 190 };
  const points = [origin]; let angle = radians[0];
  for (const length of [100, 100, 60]) {
    const previous = points[points.length - 1];
    points.push({ x: previous.x + length * scale * Math.cos(angle), y: previous.y - length * scale * Math.sin(angle) });
    if (points.length === 2) angle += radians[1];
    else if (points.length === 3) angle += radians[2];
  }
  return <svg viewBox="0 0 360 230" role="img" aria-label="Illustrative simulated arm pose" style={{ width: '100%', maxHeight: 220 }}>
    <path d="M30 191 H330" stroke="#32405d" strokeWidth="2" />
    <text x="16" y="215" fill="#91a0ba" fontSize="11">SIMULATION GEOMETRY ONLY</text>
    {points.slice(0, -1).map((point, index) => <line key={index} x1={point.x} y1={point.y} x2={points[index + 1].x} y2={points[index + 1].y} stroke={index === 0 ? '#778cff' : '#56d6d0'} strokeWidth="10" strokeLinecap="round" />)}
    {points.slice(0, -1).map((point, index) => <circle key={`joint-${index}`} cx={point.x} cy={point.y} r="8" fill="#d9e3ff" stroke="#101827" strokeWidth="3" />)}
    <circle cx={points[3].x} cy={points[3].y} r="7" fill="#ffbe63" />
  </svg>;
}

const CameraSurface = React.memo(function CameraSurface({
  video, canvas, phoneEnabled, phoneConnected, cameraOn, fallback,
}: {
  video: React.RefObject<HTMLVideoElement>;
  canvas: React.RefObject<HTMLCanvasElement>;
  phoneEnabled: boolean;
  phoneConnected: boolean;
  cameraOn: boolean;
  fallback: string;
}) {
  const showPhone = phoneEnabled && phoneConnected;
  return <article className="camera-card">
    <div className="camera-frame">
      <img className={`phone-feed${showPhone ? ' visible' : ''}`} src={phoneEnabled ? '/api/phone/stream' : undefined} alt="Live iPhone RGB stream" />
      <video className={`browser-feed${!showPhone && cameraOn ? ' visible' : ''}`} ref={video} muted playsInline />
      <canvas ref={canvas} />
      {!showPhone && !cameraOn && <div className="cross">{fallback}</div>}
    </div>
  </article>;
});

function App() {
  const [page, setPage] = React.useState('Live Teleop');
  const [state, setState] = React.useState<State>(empty);
  const [error, setError] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  const [cameraOn, setCameraOn] = React.useState(false);
  const [gesture, setGesture] = React.useState('Waiting');
  const [modelsStatus, setModelsStatus] = React.useState('Models not loaded');
  const [lastScan, setLastScan] = React.useState<Cube[]>([]);
  const video = React.useRef<HTMLVideoElement>(null);
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const stream = React.useRef<MediaStream | null>(null);
  const pose = React.useRef<PoseLandmarker | null>(null);
  const hands = React.useRef<HandLandmarker | null>(null);
  const raf = React.useRef<number>(0);
  const lastSent = React.useRef(0);
  const lastVision = React.useRef(0);
  const lastGestureUpdate = React.useRef(0);
  const visionBusy = React.useRef(false);
  const detections = React.useRef<Cube[]>([]);
  const pendingState = React.useRef<State | null>(null);
  const lastRenderedState = React.useRef('');

  React.useEffect(() => {
    let alive = true;
    const load = () => fetch('/api/status').then(r => r.json()).then(s => { if (alive) pendingState.current = s; }).catch(() => {});
    load();
    const wsUrl = new URL('/ws', location.href);
    wsUrl.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(wsUrl);
    ws.onmessage = event => { try { pendingState.current = JSON.parse(event.data); } catch { /* Ignore malformed status updates. */ } };
    ws.onerror = () => setError('Backend websocket unavailable; start FastAPI on port 8000.');
    const timer = window.setInterval(load, 3000);
    const telemetryTimer = window.setInterval(() => {
      const next = pendingState.current;
      if (!next) return;
      const serialized = JSON.stringify(next);
      if (serialized !== lastRenderedState.current) {
        lastRenderedState.current = serialized;
        setState(next);
      }
    }, 250);
    return () => {
      alive = false;
      window.clearInterval(timer);
      window.clearInterval(telemetryTimer);
      ws.close();
      cancelAnimationFrame(raf.current);
      stream.current?.getTracks().forEach(track => track.stop());
      pose.current?.close();
      hands.current?.close();
    };
  }, []);

  async function action(path: string) {
    setBusy(true); setError('');
    try {
      const response = await fetch(`/api${path}`, { method: 'POST', headers: { 'content-type': 'application/json' } });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Request failed');
      setState(data.state || data);
    } catch (e) { setError(String(e)); }
    finally { setBusy(false); }
  }

  async function initModels() {
    if (pose.current && hands.current) return;
    setModelsStatus('Loading MediaPipe models...');
    const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm');
    try {
      pose.current = await PoseLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: POSE_MODEL, delegate: 'GPU' }, runningMode: 'VIDEO', numPoses: 1,
      });
      hands.current = await HandLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: HAND_MODEL, delegate: 'GPU' }, runningMode: 'VIDEO', numHands: 2,
      });
    } catch {
      pose.current?.close(); hands.current?.close(); pose.current = null; hands.current = null;
      pose.current = await PoseLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: POSE_MODEL }, runningMode: 'VIDEO', numPoses: 1,
      });
      hands.current = await HandLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: HAND_MODEL }, runningMode: 'VIDEO', numHands: 2,
      });
    }
    setModelsStatus('Pose and hand models ready');
  }

  function stopCamera() {
    cancelAnimationFrame(raf.current);
    stream.current?.getTracks().forEach(track => track.stop());
    stream.current = null; setCameraOn(false); detections.current = [];
    if (video.current) video.current.srcObject = null;
  }

  function runFrames() {
    const tick = async (now: number) => {
      const currentVideo = video.current;
      if (!currentVideo || currentVideo.readyState < 2) { raf.current = requestAnimationFrame(tick); return; }
      const overlay = canvas.current;
      if (overlay) {
        if (overlay.width !== currentVideo.videoWidth || overlay.height !== currentVideo.videoHeight) {
          overlay.width = currentVideo.videoWidth; overlay.height = currentVideo.videoHeight;
        }
        const ctx = overlay.getContext('2d');
        ctx?.clearRect(0, 0, overlay.width, overlay.height);
        if (page === 'Autonomous Sort' && ctx) {
          ctx.font = '16px sans-serif'; ctx.lineWidth = 3;
          for (const cube of detections.current) {
            const [x, y, w, h] = cube.bbox;
            ctx.strokeStyle = '#79f0c0'; ctx.fillStyle = '#79f0c0';
            ctx.strokeRect(x, y, w, h);
            ctx.fillText(`${cube.colour} ${(cube.confidence * 100).toFixed(0)}%`, x, y > 20 ? y - 6 : 18);
          }
        }
      }

      if (page === 'Live Teleop' && pose.current && hands.current) {
        try {
          const poseResult = pose.current.detectForVideo(currentVideo, now);
          const handResult = hands.current.detectForVideo(currentVideo, now);
          const landmarks = poseResult.landmarks?.[0];
          const wrist = landmarks?.[16];
          const worldWrist = poseResult.worldLandmarks?.[0]?.[16];
          const confidence = wrist ? Math.min(1, wrist.visibility ?? 0.8) : 0;
          let clutch = true; let gripperClosed = false;
          const labels = (handResult.handedness || []).map(item => item?.[0]?.categoryName?.toLowerCase() || '');
          const rightIndex = labels.indexOf('right'); const leftIndex = labels.indexOf('left');
          let gestureText = 'Right hand not detected / clutch held';
          if (rightIndex >= 0) {
            const right = handResult.landmarks[rightIndex];
            const palm = Math.max(0.025, Math.hypot(right[9].x - right[0].x, right[9].y - right[0].y));
            const distance = (a: number, b: number) => Math.hypot(right[a].x - right[b].x, right[a].y - right[b].y);
            const curl = (distance(8, 0) + distance(12, 0) + distance(16, 0) + distance(20, 0)) / (4 * palm);
            clutch = curl < 1.35;
            gestureText = clutch ? 'Right fist / clutch held' : 'Right open hand / tracking';
          }
          if (leftIndex >= 0) {
            const left = handResult.landmarks[leftIndex];
            const palm = Math.max(0.025, Math.hypot(left[9].x - left[0].x, left[9].y - left[0].y));
            gripperClosed = Math.hypot(left[4].x - left[8].x, left[4].y - left[8].y) / palm < 0.38;
            if (gripperClosed) gestureText = 'Left pinch / gripper closed';
          }
          if (now - lastGestureUpdate.current >= 250) {
            lastGestureUpdate.current = now;
            setGesture(gestureText);
          }
          if (overlay && landmarks) {
            const ctx = overlay.getContext('2d');
            if (ctx) {
              ctx.fillStyle = '#70e1ff';
              for (const point of landmarks) {
                ctx.beginPath(); ctx.arc(point.x * overlay.width, point.y * overlay.height, 3, 0, Math.PI * 2); ctx.fill();
              }
              if (wrist) {
                ctx.fillStyle = '#ffbe63'; ctx.beginPath();
                ctx.arc(wrist.x * overlay.width, wrist.y * overlay.height, 8, 0, Math.PI * 2); ctx.fill();
              }
            }
          }
          if (now - lastSent.current > 100) {
            lastSent.current = now;
            const xyz = worldWrist ? [worldWrist.x, worldWrist.y, worldWrist.z] : wrist ? [wrist.x - 0.5, 0.5 - wrist.y, wrist.z] : [0, 0, 0];
            fetch('/api/teleop/observation', {
              method: 'POST', headers: { 'content-type': 'application/json' },
              body: JSON.stringify({ wrist: xyz, confidence: wrist ? confidence : 0, clutch: wrist ? clutch : true,
                gripper_closed: wrist ? gripperClosed : false, timestamp: Date.now() / 1000 }),
            }).catch(() => {});
          }
        } catch (e) { setModelsStatus(`Tracking error: ${String(e)}`); }
      }

      if (page === 'Autonomous Sort' && now - lastVision.current > 650 && !visionBusy.current) {
        lastVision.current = now; visionBusy.current = true;
        try {
          const frameCanvas = document.createElement('canvas');
          frameCanvas.width = currentVideo.videoWidth; frameCanvas.height = currentVideo.videoHeight;
          frameCanvas.getContext('2d')?.drawImage(currentVideo, 0, 0);
          const blob = await new Promise<Blob | null>(resolve => frameCanvas.toBlob(resolve, 'image/jpeg', 0.75));
          if (blob) {
            const form = new FormData(); form.append('file', blob, 'frame.jpg');
            const response = await fetch('/api/vision/frame', { method: 'POST', body: form });
            if (!response.ok) throw new Error(`RGB perception failed: HTTP ${response.status}`);
            const result = await response.json(); detections.current = result.cubes || []; setLastScan(result.cubes || []);
          }
        } catch (e) { setError(`RGB perception request failed: ${String(e)}`); }
        finally { visionBusy.current = false; }
      }
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
  }

  async function startCamera() {
    try {
      const cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: page === 'Autonomous Sort' ? 'environment' : 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
      stream.current = cameraStream;
      if (video.current) { video.current.srcObject = cameraStream; await video.current.play(); }
      if (page === 'Live Teleop') await initModels();
      setCameraOn(true); setError(''); runFrames();
    } catch (e) { setError(`Camera or MediaPipe unavailable: ${String(e)}`); }
  }

  React.useEffect(() => {
    if (!cameraOn) return;
    stopCamera();
    void startCamera();
    // A page switch intentionally restarts the webcam with the appropriate lens preference.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page]);

  async function scan() {
    if (!lastScan.length && !state.cubes.length) { setError('Start a camera first. Workspace calibration is required for table millimetres.'); return; }
    setError('Latest detections are shown. Sorting is preview-only; no motion is connected.');
  }

  const shownCubes = lastScan.length ? lastScan : state.cubes;
  return <main>
    <aside>
      <h1>H2R <small>CONTROL</small></h1>
      {['Live Teleop', 'Autonomous Sort', 'Calibration'].map(item =>
        <button key={item} className={page === item ? 'sel' : ''} onClick={() => setPage(item)}>{item}</button>)}
      <p className="muted">SYSTEM STATUS</p>
      <p>Simulated mode</p>
      <p>{state.calibration_complete ? 'Calibration valid' : 'Calibration incomplete'}</p>
      <p className="muted">{state.movement_state}</p>
      <p className="muted">Physical actuation disabled</p>
    </aside>
    <section>
      <header><div><p className="muted">ROBOT OPERATIONS / {page.toUpperCase()}</p><h2>{page}</h2></div><span className="badge">MOCK MODE</span></header>
      {error && <div className="error">{error}</div>}
      {page === 'Live Teleop' ? <>
        <div className="grid">
          <CameraSurface video={video} canvas={canvas} phoneEnabled={false} phoneConnected={false} cameraOn={cameraOn} fallback="Start webcam to begin live tracking" />
          <article className="telemetry-panel"><h3>Tracking diagnostics</h3><label>POSE TRACKING</label><strong className="telemetry-value">{state.tracking.state}</strong><label>HAND GESTURE</label><strong className="telemetry-value">{gesture}</strong><label>CONFIDENCE</label><strong className="telemetry-value">{Math.round(state.tracking.confidence * 100)}%</strong><label>PI AGENT</label><strong className="telemetry-value">{state.agent?.connected ? 'Connected / status only' : 'Not connected'}</strong><label>MODEL STATUS</label><strong className="telemetry-value">{modelsStatus}</strong></article>
        </div>
        <div className="grid lower">
          <article><h3>Robot Cartesian target</h3><div className="nums">{['X', 'Y', 'Z'].map((axis, i) => <span key={axis}>{axis}<b>{state.target_mm?.[i]?.toFixed(1) ?? '--'} mm</b></span>)}</div><ArmPreview joints={state.commanded_joints_deg} /><p className="muted">Illustrative simulation geometry only; not the acrylic-arm calibration.</p><p>Simulated joints (deg): {state.commanded_joints_deg?.map(value => value.toFixed(1)).join(' / ') ?? '--'}</p><div className="buttons"><button onClick={cameraOn ? stopCamera : () => void startCamera()}>{cameraOn ? 'Stop camera' : 'Start webcam + tracking'}</button><button onClick={() => void action('/teleop/enable')} disabled={busy || state.estop || state.teleop_enabled}>Enable target preview</button><button onClick={() => void action('/teleop/hold')} disabled={busy}>Hold</button><button className="danger" onClick={() => void action('/estop')} disabled={busy || state.estop}>Emergency stop latch</button></div></article>
          <article><h3>Safety and status</h3><p>{state.estop ? 'E-stop latched' : state.teleop_enabled ? 'Preview enabled / hardware remains disabled' : 'Explicit enable required'}</p><p>Human tracking sends target observations only. No motor command path is connected.</p></article>
        </div>
      </> : page === 'Autonomous Sort' ? <>
        <div className="grid">
          <CameraSurface video={video} canvas={canvas} phoneEnabled phoneConnected={Boolean(state.phone?.connected)} cameraOn={cameraOn} fallback="Start browser camera or connect iPhone sensor" />
          <article className="telemetry-panel"><h3>Workspace perception</h3><label>CAMERA</label><strong className="telemetry-value">{state.camera.state}</strong><label>IPHONE RGB + DEPTH</label><strong className="telemetry-value">{state.phone?.connected ? `${state.phone.tracking || 'Connected'} · depth ${state.phone.depth_used ? 'used' : state.phone.depth_available ? 'received' : 'unavailable'}` : 'Not connected'}</strong><label>DEPTH PAYLOAD</label><strong className="telemetry-value">{state.phone?.depth_bytes ? `${(state.phone.depth_bytes / 1024).toFixed(0)} KB` : '—'}</strong><label>WORKSPACE CALIBRATION</label><strong className="telemetry-value">{state.camera.calibrated ? 'Valid' : 'Required'}</strong><label>DETECTED CUBES / CONFIDENCE</label><strong className="telemetry-value">{shownCubes.length ? shownCubes.map(cube => `${cube.colour} ${Math.round(cube.confidence * 100)}%`).join(' · ') : 'No cubes detected'}</strong><div className="buttons"><button onClick={cameraOn ? stopCamera : () => void startCamera()}>{cameraOn ? 'Stop camera' : 'Start camera'}</button><button onClick={() => void scan()} disabled={!cameraOn && !state.phone?.connected}>Scan workspace</button></div><div className="cube-results">{shownCubes.map(cube => <p key={cube.id}>{cube.colour} / pixel ({cube.pixel.map(n => n.toFixed(0)).join(', ')}) / {cube.workspace_mm ? `${cube.workspace_mm.x_mm.toFixed(1)}, ${cube.workspace_mm.y_mm.toFixed(1)} mm` : 'table calibration pending'} / {cube.world_surface_m ? `ARKit world surface ${cube.world_surface_m.x_m.toFixed(3)}, ${cube.world_surface_m.y_m.toFixed(3)}, ${cube.world_surface_m.z_m.toFixed(3)} m` : 'valid LiDAR unavailable'}</p>)}</div><p className="muted">Detection and preview only. No autonomous hardware execution.</p></article>
        </div>
      </> : <div className="grid">
        <article><h3>Robot profile</h3><p>Five configurable actuators; channel and pulse calibration unset.</p><p>Link lengths and joint limits must be measured.</p><button onClick={() => fetch('/api/profile').then(r => r.json()).then(data => window.alert(JSON.stringify(data, null, 2)))}>View profile</button></article>
        <article><h3>Camera calibration</h3><p>Four measured workspace corners are required for pixel-to-table millimetres.</p><p>Robot-base-to-workspace transform remains uncommissioned.</p><p>Raspberry Pi agent: {state.agent?.connected ? 'connected / actuator commands disabled' : 'not connected'}</p></article>
      </div>}
    </section>
  </main>;
}

createRoot(document.getElementById('root')!).render(<App />);
