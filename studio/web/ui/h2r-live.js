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
let lastFrameId = null;
let lastFrameAt = 0;
let lastObjectIds = '';
let selectedValidationId = '';
const referencePositions = new Map();
const STALE_AFTER_MS = 2000;

function setText(id, value) {
  const node = $(id);
  if (node && node.textContent !== String(value)) node.textContent = String(value);
}

const finite = (value) => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
const mm = (value) => finite(value) ? `${(Number(value) * 1000).toFixed(0)} mm` : 'N/A';
const colourValue = (colour) => ({ red: '#ff7067', green: '#83dc9a', blue: '#78aaff', yellow: '#f2d98b' }[String(colour || '').toLowerCase()] || '#899690');
const displayConfidence = (value) => finite(value) ? `${(Number(value) * 100).toFixed(0)}%` : 'N/A';

function positionFor(cube) {
  const table = cube.workspace_mm;
  if (table && finite(table.x_mm) && finite(table.y_mm)) {
    return { frame: 'Table map · operator-defined axes', values: [table.x_mm, table.y_mm, null], overlay: `TABLE ${Number(table.x_mm).toFixed(0)}, ${Number(table.y_mm).toFixed(0)} mm · Z N/A` };
  }
  const world = cube.world_surface_m;
  if (world && finite(world.x_m) && finite(world.y_m) && finite(world.z_m)) {
    return { frame: 'ARKit world · visible surface point', values: [world.x_m * 1000, world.y_m * 1000, world.z_m * 1000], overlay: `WORLD ${mm(world.x_m)} · ${mm(world.y_m)} · ${mm(world.z_m)}` };
  }
  return { frame: '3D position unavailable', values: null, overlay: '3D N/A' };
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
  const stale = !lastFrameAt || performance.now() - lastFrameAt > STALE_AFTER_MS;
  frameStage.classList.toggle('stale', stale && (cubes || []).length > 0);
  setText('detection-freshness', !(cubes || []).length ? 'No detections in current status' : stale ? 'Detection data stale' : 'Detection data current');
  $('detection-freshness').className = `video-meta ${stale && (cubes || []).length ? 'stream-stale' : ''}`;
  const overlayKey = JSON.stringify([sizeKey, cubes || [], camera?.workspace_image_corners_px || [], stale]);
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
    const empty = document.createElement('p');
    empty.className = 'small'; empty.textContent = 'No cube detections in the current status payload.';
    rows.append(empty);
    return;
  }
  for (const cube of cubes || []) {
    const [x, y, width, height] = cube.bbox || [];
    const hasBox = [x, y, width, height].every(Number.isFinite) && width > 0 && height > 0;
    const pixel = Array.isArray(cube.pixel) && cube.pixel.length >= 2 && cube.pixel.every(Number.isFinite) ? cube.pixel : null;
    let center = null;
    if (hasBox) {
      const box = rotated ? [rawHeight - y - height, x, height, width] : [x, y, width, height];
      center = [box[0] + box[2] / 2, box[1] + box[3] / 2];
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', box[0]); rect.setAttribute('y', box[1]); rect.setAttribute('width', box[2]); rect.setAttribute('height', box[3]);
      rect.setAttribute('fill', 'none'); rect.setAttribute('stroke', colourValue(cube.colour)); rect.setAttribute('stroke-width', String(Math.max(2, displayWidth / 500)));
      overlay.append(rect);
    } else if (pixel) center = rotated ? [rawHeight - pixel[1], pixel[0]] : pixel;
    if (center) {
      const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dot.setAttribute('cx', center[0]); dot.setAttribute('cy', center[1]); dot.setAttribute('r', String(Math.max(5, displayWidth / 180)));
      dot.setAttribute('fill', colourValue(cube.colour)); dot.setAttribute('stroke', '#08100d'); dot.setAttribute('stroke-width', String(Math.max(2, displayWidth / 500)));
      overlay.append(dot);
      const pos = positionFor(cube);
      const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      label.setAttribute('x', center[0] + 10); label.setAttribute('y', Math.max(18, center[1] - 12));
      label.setAttribute('fill', '#e8f0e9'); label.setAttribute('font-size', String(Math.max(13, displayWidth / 85)));
      label.setAttribute('font-family', 'monospace'); label.setAttribute('paint-order', 'stroke'); label.setAttribute('stroke', '#08100d'); label.setAttribute('stroke-width', '4');
      label.textContent = `${String(cube.colour || 'UNKNOWN').toUpperCase()} · ${cube.id || 'ID N/A'}`;
      const coordinates = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      coordinates.setAttribute('x', center[0] + 10); coordinates.setAttribute('y', Math.max(34, center[1] + 6));
      coordinates.setAttribute('fill', '#e8f0e9'); coordinates.setAttribute('font-size', String(Math.max(11, displayWidth / 110)));
      coordinates.setAttribute('font-family', 'monospace'); coordinates.setAttribute('paint-order', 'stroke'); coordinates.setAttribute('stroke', '#08100d'); coordinates.setAttribute('stroke-width', '4');
      coordinates.textContent = pos.overlay;
      overlay.append(label, coordinates);
    }

    const card = document.createElement('article');
    card.className = 'object-card'; card.style.setProperty('--cube', colourValue(cube.colour));
    const head = document.createElement('div'); head.className = 'object-head';
    const title = document.createElement('span'); title.className = 'object-title'; title.textContent = `${String(cube.colour || 'Unknown').toUpperCase()} CUBE · ${cube.id || 'ID N/A'}`;
    const confidenceKnown = finite(cube.confidence);
    const lowConfidence = confidenceKnown && Number(cube.confidence) < 0.8; // same existing planner confidence gate
    const status = document.createElement('span');
    status.className = `object-state ${stale || lowConfidence ? 'warn' : confidenceKnown ? 'ok' : 'muted'}`;
    status.textContent = stale ? 'Stale' : !confidenceKnown ? 'Confidence N/A' : lowConfidence ? 'Low confidence' : 'Tracking';
    head.append(title, status); card.append(head);
    const position = positionFor(cube);
    const coords = document.createElement('div'); coords.className = 'coord-grid';
    for (let axis = 0; axis < 3; axis += 1) {
      const part = document.createElement('div'); part.className = 'coord';
      const name = document.createElement('span'); name.textContent = `${['X', 'Y', 'Z'][axis]} · ${position.frame.startsWith('ARKit') ? 'world' : position.frame.startsWith('Table') ? 'table map' : 'position'}`;
      const value = document.createElement('b'); value.textContent = position.values && position.values[axis] !== null ? `${Number(position.values[axis]).toFixed(1)} mm` : 'N/A';
      part.append(name, value); coords.append(part);
    }
    card.append(coords);
    const meta = document.createElement('div'); meta.className = 'object-meta';
    const detection = document.createElement('span'); detection.textContent = `Detection confidence: ${displayConfidence(cube.confidence)}`; meta.append(detection);
    const depth = cube.depth_quality?.confidence;
    const depthConfidence = document.createElement('span'); depthConfidence.textContent = `ARKit depth confidence code: ${finite(depth) ? depth : 'N/A'}`; meta.append(depthConfidence);
    const visibility = document.createElement('span'); visibility.textContent = 'Visibility / occlusion: N/A'; meta.append(visibility);
    const pixelInfo = document.createElement('span'); pixelInfo.textContent = pixel ? `Image centre: ${pixel.map((n) => Number(n).toFixed(1)).join(', ')} px${hasBox ? ` · box ${width} × ${height} px` : ''}` : 'Image point: N/A'; meta.append(pixelInfo);
    const targetInfo = document.createElement('span'); targetInfo.textContent = 'Bin coordinates and cube-to-bin distance: unavailable'; meta.append(targetInfo);
    card.append(meta);
    const actions = document.createElement('div'); actions.className = 'object-actions';
    const planButton = document.createElement('button');
    planButton.textContent = 'Preview';
    planButton.addEventListener('click', async () => {
      try {
        const data = await post('/api/sorting/preview', { target: cube, destination: `${cube.colour}-bin` });
        setText('sort-gate', `Preview requested for planner destination ${cube.colour}-bin: ${(data.sequence || []).join(' → ')}. No bin position was supplied; physical execution remains disabled.`);
      } catch (error) { setText('sort-gate', error.message); }
    });
    const planNote = document.createElement('small'); planNote.textContent = `Planner label: ${cube.colour}-bin · no target coordinates`;
    actions.append(planButton, planNote); card.append(actions); rows.append(card);
  }
}

function renderValidation(cubes, camera) {
  const select = $('validation-cube');
  const ids = (cubes || []).map((cube) => String(cube.id || '')).filter(Boolean);
  const idKey = ids.join('|');
  if (idKey !== lastObjectIds) {
    const previous = selectedValidationId;
    select.replaceChildren();
    for (const id of ids) { const option = document.createElement('option'); option.value = id; option.textContent = id; select.append(option); }
    if (!ids.length) { const option = document.createElement('option'); option.value = ''; option.textContent = 'No tracked cubes'; select.append(option); }
    selectedValidationId = ids.includes(previous) ? previous : (ids[0] || '');
    select.value = selectedValidationId;
    lastObjectIds = idKey;
    const reference = referencePositions.get(selectedValidationId) || {};
    $('ref-x').value = reference.x ?? ''; $('ref-y').value = reference.y ?? ''; $('ref-z').value = reference.z ?? '';
  }
  const cube = (cubes || []).find((item) => String(item.id || '') === selectedValidationId);
  const table = cube?.workspace_mm;
  const valid = Boolean(camera?.calibrated && table && finite(table.x_mm) && finite(table.y_mm));
  setText('validation-frame', valid ? 'Same frame · table map XY' : 'Table coordinates not calibrated');
  for (const input of [$('ref-x'), $('ref-y'), $('ref-z')]) input.disabled = !valid;
  const referenceX = $('ref-x').value === '' ? NaN : Number($('ref-x').value);
  const referenceY = $('ref-y').value === '' ? NaN : Number($('ref-y').value);
  setText('error-x', valid && Number.isFinite(referenceX) ? `X absolute error · ${Math.abs(referenceX - table.x_mm).toFixed(1)} mm` : 'X error · N/A');
  setText('error-y', valid && Number.isFinite(referenceY) ? `Y absolute error · ${Math.abs(referenceY - table.y_mm).toFixed(1)} mm` : 'Y error · N/A');
  setText('error-z', 'Z error · N/A (table Z unavailable)');
  setText('validation-note', valid
    ? 'X/Y use the same operator-defined table map. Z cannot be compared: the current calibrated transform is planar only. ARKit world coordinates are not mixed into this result.'
    : 'Select a cube with a calibrated table map to compare planar coordinates. The ARKit world point uses a different frame and is not mixed into this comparison.');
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
  const frameId = phone.frame_id ?? phone.frames_received;
  if (finite(frameId) && frameId !== lastFrameId) { lastFrameId = frameId; lastFrameAt = performance.now(); }
  const frameCurrent = Boolean(lastFrameAt && performance.now() - lastFrameAt <= STALE_AFTER_MS);
  frameStage.classList.toggle('offline', !connected);
  $('video-waiting').hidden = connected && Number(phone.frames_received) > 0;
  setText('phone-state', connected ? 'Connected' : 'Not connected');
  $('phone-state').className = connected ? 'ok' : 'bad';
  setText('phone-protocol', phone.handshake || 'H2R1');
  setText('frame-count', phone.frames_received ?? 0);
  setText('frame-rate', finite(phone.fps) ? `${Number(phone.fps).toFixed(1)} FPS` : 'N/A');
  setText('rgb-size', phone.rgb_width && phone.rgb_height ? `${phone.rgb_width} × ${phone.rgb_height}` : 'N/A');
  setText('depth-size', phone.depth_width && phone.depth_height ? `${phone.depth_width} × ${phone.depth_height}` : 'N/A');
  setText('depth-state', phone.depth_available ? `${phone.depth_used ? 'Available · used' : 'Available · not used'}` : phone.connected ? 'Unavailable' : 'N/A');
  $('depth-state').className = phone.depth_available ? 'ok' : 'muted';
  setText('confidence-size', phone.confidence_length ? `${phone.confidence_length} bytes` : 'N/A');
  setText('vision-ms', finite(phone.vision_processing_ms) ? `${Number(phone.vision_processing_ms).toFixed(1)} ms` : 'N/A');
  setText('tracking-state', connected ? `ARKit camera tracking: ${phone.tracking || 'N/A'} · RGB/depth remain in raw sensor coordinates for perception.` : 'Waiting for an iPhone H2R1 connection.');
  setText('track-status', !connected ? 'Not connected' : frameCurrent ? 'Updating' : 'Stale');
  $('track-status').className = !connected ? 'bad' : frameCurrent ? 'ok' : 'warn';
  const teleop = state.tracking || {};
  const teleopConfidence = finite(teleop.confidence) ? ` · confidence ${displayConfidence(teleop.confidence)}` : '';
  setText('teleop-observation', teleop.state && teleop.state !== 'unavailable' ? `${teleop.state}${teleopConfidence}` : 'N/A');
  $('teleop-observation').className = teleop.state === 'tracking' ? 'ok' : teleop.state && teleop.state !== 'unavailable' ? 'warn' : 'muted';
  setText('orientation', camera.display_orientation === 'clockwise-90'
    ? `Landscape preview: clockwise 90° from ${camera.width} × ${camera.height} raw sensor pixels · depth/perception remain raw-aligned.`
    : camera.display_orientation === 'landscape-native'
      ? `Landscape preview uses raw ${camera.width} × ${camera.height} sensor pixels.`
      : 'Orientation: waiting for camera metadata');
  setText('camera-state', camera.state || 'Disconnected');
  setText('calibration-state', camera.calibrated ? 'Valid' : 'Required');
  $('calibration-state').className = camera.calibrated ? 'ok' : 'muted';
  setText('pi-state', state.agent?.connected ? 'Connected · status only' : 'Not connected');
  setText('api-state', apiConnected ? 'Connected' : 'Offline');
  setText('mode-state', state.mode || 'simulated');
  setText('arm-calibration', state.calibration_complete ? 'Reported complete' : 'Not commissioned');
  $('api-state').className = apiConnected ? 'ok' : 'bad';
  const enable = $('enable-preview');
  enable.textContent = state.teleop_enabled ? 'Target preview enabled' : 'Enable simulated target preview';
  enable.disabled = Boolean(state.estop);
  setText('sort-gate', state.calibration_complete
    ? 'Sorting remains preview-only; physical task execution is disabled.'
    : 'Sorting preview held: measured robot calibration is incomplete.');
  renderCubes(state.cubes || [], camera);
  renderValidation(state.cubes || [], camera);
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

$('validation-cube').addEventListener('change', (event) => {
  selectedValidationId = event.target.value;
  const reference = referencePositions.get(selectedValidationId) || {};
  $('ref-x').value = reference.x ?? ''; $('ref-y').value = reference.y ?? ''; $('ref-z').value = reference.z ?? '';
  renderValidation(latest?.cubes || [], latest?.camera || {});
});
for (const [axis, id] of [['x', 'ref-x'], ['y', 'ref-y'], ['z', 'ref-z']]) {
  $(id).addEventListener('input', (event) => {
    const reference = referencePositions.get(selectedValidationId) || {};
    reference[axis] = event.target.value;
    referencePositions.set(selectedValidationId, reference);
    renderValidation(latest?.cubes || [], latest?.camera || {});
  });
}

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

