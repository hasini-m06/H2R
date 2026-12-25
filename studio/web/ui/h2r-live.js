// H2R sensor and workspace view inside the original CODE RED Studio.
// The camera element is permanent; API telemetry is painted independently at 4 Hz.
const API = 'http://127.0.0.1:8000';
const $ = (id) => document.getElementById(id);
const feed = $('phone-feed');
const frameStage = $('video-frame');
const overlay = $('detection-overlay');
let latest = null;
let socket = null;
let reconnectTimer = 0;
let apiConnected = false;
let calibrating = false;
let calibrationPoints = [];
let lastPreviewSize = '';
let lastOverlayKey = '';

function setText(id, value) {
  const node = $(id);
  if (node && node.textContent !== String(value)) node.textContent = String(value);
}

async function fetchStatus() {
  try {
    const response = await fetch(`${API}/api/status`, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    latest = await response.json();
    apiConnected = true;
  } catch {
    if (!socket || socket.readyState !== WebSocket.OPEN) apiConnected = false;
  }
}

function connectStatus() {
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) return;
  socket = new WebSocket('ws://127.0.0.1:8000/ws');
  socket.onopen = () => { apiConnected = true; };
  socket.onmessage = (event) => {
    try { latest = JSON.parse(event.data); apiConnected = true; } catch { /* ignore malformed status */ }
  };
  socket.onerror = () => { apiConnected = false; };
  socket.onclose = () => {
    apiConnected = false;
    window.clearTimeout(reconnectTimer);
    reconnectTimer = window.setTimeout(connectStatus, 1000);
  };
}

function pointForPreview(x, y, camera) {
  const rect = frameStage.getBoundingClientRect();
  if (!rect.width || !rect.height || !camera?.display_width || !camera?.display_height) return null;
  const displayX = (x - rect.left) / rect.width * camera.display_width;
  const displayY = (y - rect.top) / rect.height * camera.display_height;
  if (camera.display_orientation === 'clockwise-90') {
    return [displayY, camera.height - displayX];
  }
  return [displayX, displayY];
}

function renderCubes(cubes, camera) {
  const rawWidth = Number(camera?.width) || 4;
  const rawHeight = Number(camera?.height) || 3;
  const rotated = camera?.display_orientation === 'clockwise-90';
  const displayWidth = Number(camera?.display_width) || (rotated ? rawHeight : rawWidth);
  const displayHeight = Number(camera?.display_height) || (rotated ? rawWidth : rawHeight);
  const sizeKey = `${displayWidth}x${displayHeight}:${rotated}`;
  if (sizeKey !== lastPreviewSize) {
    overlay.setAttribute('viewBox', `0 0 ${displayWidth} ${displayHeight}`);
    lastPreviewSize = sizeKey;
  }
  const overlayKey = JSON.stringify([sizeKey, cubes || [], camera?.workspace_image_corners_px || []]);
  if (overlayKey === lastOverlayKey) return;
  lastOverlayKey = overlayKey;
  overlay.replaceChildren();
  const workspace = camera?.workspace_image_corners_px;
  if (Array.isArray(workspace) && workspace.length === 4) {
    const points = workspace.map(([x, y]) => rotated ? [rawHeight - y, x] : [x, y]);
    const polygon = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    polygon.setAttribute('points', points.map((point) => point.join(',')).join(' '));
    polygon.setAttribute('fill', 'none'); polygon.setAttribute('stroke', '#72dfe0');
    polygon.setAttribute('stroke-width', String(Math.max(2, displayWidth / 500)));
    polygon.setAttribute('stroke-dasharray', `${Math.max(5, displayWidth / 80)} ${Math.max(4, displayWidth / 120)}`);
    overlay.append(polygon);
  }
  const rows = $('cubes');
  rows.replaceChildren();
  if (!(cubes || []).length) {
    const row = document.createElement('tr');
    row.innerHTML = '<td colspan="6">No detections yet.</td>';
    rows.append(row);
    return;
  }
  for (const cube of cubes || []) {
    const [x, y, width, height] = cube.bbox || [];
    if (![x, y, width, height].every(Number.isFinite)) continue;
    const box = rotated ? [rawHeight - y - height, x, height, width] : [x, y, width, height];
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', box[0]); rect.setAttribute('y', box[1]);
    rect.setAttribute('width', box[2]); rect.setAttribute('height', box[3]);
    rect.setAttribute('fill', 'none'); rect.setAttribute('stroke', '#baf56c'); rect.setAttribute('stroke-width', String(Math.max(2, displayWidth / 500)));
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', box[0]); label.setAttribute('y', Math.max(15, box[1] - 5));
    label.setAttribute('fill', '#baf56c'); label.setAttribute('font-size', String(Math.max(14, displayWidth / 70)));
    label.setAttribute('font-family', 'monospace');
    label.textContent = `${cube.colour} ${Math.round((cube.confidence || 0) * 100)}%`;
    overlay.append(rect, label);
    const row = document.createElement('tr');
    const world = cube.world_surface_m;
    const table = cube.workspace_mm;
    const cells = [cube.colour, `${Math.round((cube.confidence || 0) * 100)}%`,
      (cube.pixel || []).map((n) => Number(n).toFixed(1)).join(', '),
      table ? `${table.x_mm.toFixed(1)}, ${table.y_mm.toFixed(1)}` : 'uncalibrated',
      world ? `${world.x_m.toFixed(3)}, ${world.y_m.toFixed(3)}, ${world.z_m.toFixed(3)}` : 'unavailable'];
    cells.forEach((value) => {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    });
    const planCell = document.createElement('td');
    const planButton = document.createElement('button');
    planButton.textContent = 'Preview';
    planButton.addEventListener('click', async () => {
      try {
        const data = await post('/api/sorting/preview', { target: cube, destination: `${cube.colour}-bin` });
        setText('sort-gate', `Plan preview ready: ${(data.sequence || []).join(' → ')}. Physical execution remains disabled.`);
      } catch (error) { setText('sort-gate', error.message); }
    });
    planCell.append(planButton); row.append(planCell); rows.append(row);
  }
}

function renderArm(state) {
  const svg = $('arm-preview');
  const values = state.commanded_joints_deg || [0, 0, 0, 0];
  const radians = values.slice(1, 4).map((value) => value * Math.PI / 180);
  const points = [{ x: 150, y: 190 }];
  let angle = radians[0] || 0;
  for (const length of [100, 100, 60]) {
    const previous = points[points.length - 1];
    points.push({ x: previous.x + length * .72 * Math.cos(angle), y: previous.y - length * .72 * Math.sin(angle) });
    if (points.length === 2) angle += radians[1] || 0;
    else if (points.length === 3) angle += radians[2] || 0;
  }
  const parts = ['<path d="M30 191 H330" stroke="#2b3935" stroke-width="2"/>', '<text x="12" y="218" fill="#899690" font-size="10">ILLUSTRATIVE SOFTWARE GEOMETRY</text>'];
  points.slice(0, -1).forEach((point, index) => {
    const next = points[index + 1];
    parts.push(`<line x1="${point.x}" y1="${point.y}" x2="${next.x}" y2="${next.y}" stroke="${index ? '#72dfe0' : '#baf56c'}" stroke-width="10" stroke-linecap="round"/>`);
    parts.push(`<circle cx="${point.x}" cy="${point.y}" r="8" fill="#e8f0e9" stroke="#111817" stroke-width="3"/>`);
  });
  parts.push(`<circle cx="${points[3].x}" cy="${points[3].y}" r="7" fill="#f2d98b"/>`);
  svg.innerHTML = parts.join('');
  const target = state.target_mm;
  setText('robot-target', target ? `Simulated target · ${target.map((n) => Number(n).toFixed(1)).join(', ')} mm` : 'Target preview disabled · no target');
}

function render(state) {
  const phone = state.phone || {};
  const camera = state.camera || {};
  const connected = Boolean(phone.connected);
  frameStage.classList.toggle('offline', !connected);
  $('video-waiting').hidden = connected && Number(phone.frames_received) > 0;
  setText('phone-state', connected ? 'Connected' : 'Not connected');
  setText('phone-protocol', phone.handshake || 'H2R1');
  setText('frame-count', phone.frames_received ?? 0);
  setText('frame-rate', `${Number(phone.fps || 0).toFixed(1)} FPS`);
  setText('rgb-size', phone.rgb_width && phone.rgb_height ? `${phone.rgb_width} × ${phone.rgb_height}` : '—');
  setText('depth-state', phone.depth_available ? `${phone.depth_used ? 'Used' : 'Received'} · ${phone.depth_width || 0} × ${phone.depth_height || 0}` : 'Unavailable');
  setText('confidence-size', phone.confidence_length ? `${phone.confidence_length} bytes` : 'Unavailable');
  setText('vision-ms', Number.isFinite(phone.vision_processing_ms) ? `${phone.vision_processing_ms.toFixed(1)} ms` : '— ms');
  setText('tracking-state', connected ? `ARKit tracking: ${phone.tracking || 'waiting'} · RGB and depth stay in raw sensor coordinates for perception.` : 'Waiting for an iPhone H2R1 connection.');
  setText('orientation', camera.display_orientation === 'clockwise-90'
    ? `Landscape preview: clockwise 90° from ${camera.width} × ${camera.height} raw sensor pixels · depth/perception remain raw-aligned.`
    : camera.display_orientation === 'landscape-native'
      ? `Landscape preview uses raw ${camera.width} × ${camera.height} sensor pixels.`
      : 'Orientation: waiting for camera metadata');
  setText('camera-state', camera.state || 'Disconnected');
  setText('calibration-state', camera.calibrated ? 'Valid' : 'Required');
  setText('pi-state', state.agent?.connected ? 'Connected · status only' : 'Not connected');
  setText('api-state', apiConnected ? 'Connected' : 'Offline');
  setText('mode-state', state.mode || 'simulated');
  $('api-state').className = apiConnected ? 'ok' : 'bad';
  const enable = $('enable-preview');
  enable.textContent = state.teleop_enabled ? 'Target preview enabled' : 'Enable simulated target preview';
  enable.disabled = Boolean(state.estop);
  setText('sort-gate', state.calibration_complete
    ? 'Sorting remains preview-only; physical task execution is disabled.'
    : 'Sorting preview held: measured robot calibration is incomplete.');
  renderCubes(state.cubes || [], camera);
  renderArm(state);
}

function paint() {
  if (latest) render(latest);
  else setText('api-state', apiConnected ? 'Connected · waiting for status' : 'Offline');
}

async function post(path, body) {
  const response = await fetch(`${API}${path}`, {
    method: 'POST', headers: { 'content-type': 'application/json' },
    ...(body ? { body: JSON.stringify(body) } : {}),
  });
  let data;
  try { data = await response.json(); } catch { data = {}; }
  if (!response.ok) throw new Error(data.detail || `Request failed · HTTP ${response.status}`);
  if (data.state) latest = data.state;
  paint();
  return data;
}

$('enable-preview').addEventListener('click', async () => {
  try { await post('/api/teleop/enable'); setText('tracking-state', 'Simulation target preview enabled; hardware remains disabled.'); }
  catch (error) { setText('tracking-state', error.message); }
});
$('hold').addEventListener('click', async () => {
  try { await post('/api/teleop/hold'); } catch (error) { setText('tracking-state', error.message); }
});
$('estop').addEventListener('click', async () => {
  try { await post('/api/estop'); } catch (error) { setText('tracking-state', error.message); }
});

$('cal-start').addEventListener('click', () => {
  calibrating = !calibrating;
  calibrationPoints = [];
  $('cal-start').textContent = calibrating ? 'Cancel corner selection' : 'Select four table corners';
  $('calibrate').disabled = true;
  setText('cal-progress', calibrating ? 'Click far-left, far-right, near-right, near-left' : 'No corners selected');
});
frameStage.addEventListener('click', (event) => {
  if (!calibrating || !latest) return;
  const point = pointForPreview(event.clientX, event.clientY, latest.camera || {});
  if (!point) return;
  calibrationPoints.push(point);
  if (calibrationPoints.length >= 4) {
    calibrating = false;
    $('cal-start').textContent = 'Select four table corners';
    $('calibrate').disabled = false;
    setText('cal-progress', calibrationPoints.map((p, i) => `${i + 1}: ${p.map((v) => v.toFixed(1)).join(',')}`).join(' · '));
  } else setText('cal-progress', `${calibrationPoints.length}/4 corners selected`);
});
$('calibrate').addEventListener('click', async () => {
  const tableCorners = $('table-corners').value.split(';').map((part) => part.split(',').map(Number));
  if (calibrationPoints.length !== 4 || tableCorners.length !== 4 || tableCorners.some((p) => p.length !== 2 || !p.every(Number.isFinite))) {
    setText('cal-result', 'Enter four measured X,Y table points in millimetres.'); return;
  }
  try {
    await post('/api/vision/calibrate', { image_corners: calibrationPoints, table_corners_mm: tableCorners });
    setText('cal-result', 'Workspace map saved from the four selected image points and measured table coordinates.');
    $('calibrate').disabled = true;
  } catch (error) { setText('cal-result', error.message); }
});

feed.addEventListener('error', () => {
  if (latest?.phone?.connected) setText('video-waiting', 'Connected · waiting for the next landscape preview frame');
});
connectStatus();
void fetchStatus();
window.setInterval(fetchStatus, 3000);
window.setInterval(paint, 250);

