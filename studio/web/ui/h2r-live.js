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
let selectingSpatialFrame = false;
let spatialPoints = [];
let selectingBin = false;
let binPoints = [];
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
const colourValue = (colour) => ({ red: '#ff7067', green: '#83dc9a', blue: '#78aaff', yellow: '#f2d98b' }[String(colour || '').toLowerCase()] || '#899690');
const displayConfidence = (value) => finite(value) ? `${(Number(value) * 100).toFixed(0)}%` : 'N/A';

function positionFor(cube) {
  const table3d = cube.positions?.operator_table_surface_m;
  if (table3d && ['x', 'y', 'z'].every((axis) => finite(table3d[axis]))) {
    const values = ['x', 'y', 'z'].map((axis) => Number(table3d[axis]) * 1000);
    return { frame: 'Operator table · visible surface', values, overlay: `TABLE SURFACE ${values.map((value) => value.toFixed(0)).join(', ')} mm` };
  }
  const world = cube.positions?.arkit_world_surface_m;
  if (world && ['x', 'y', 'z'].every((axis) => finite(world[axis]))) {
    const values = ['x', 'y', 'z'].map((axis) => Number(world[axis]) * 1000);
    return { frame: 'ARKit world · visible surface region', values, overlay: `WORLD SURFACE ${values.map((value) => value.toFixed(0)).join(', ')} mm` };
  }
  const table = cube.positions?.planar_table_map_mm;
  if (table && finite(table.x_mm) && finite(table.y_mm)) {
    return { frame: 'Planar table map · XY only', values: [table.x_mm, table.y_mm, null], overlay: `2D TABLE ${Number(table.x_mm).toFixed(0)}, ${Number(table.y_mm).toFixed(0)} mm · Z N/A` };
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
  const scale = Math.min(rect.width / camera.display_width, rect.height / camera.display_height);
  const renderedWidth = camera.display_width * scale;
  const renderedHeight = camera.display_height * scale;
  const left = rect.left + (rect.width - renderedWidth) / 2;
  const top = rect.top + (rect.height - renderedHeight) / 2;
  if (x < left || y < top || x > left + renderedWidth || y > top + renderedHeight) return null;
  const displayX = (x - left) / scale;
  const displayY = (y - top) / scale;
  if (camera.display_orientation === 'clockwise-90') {
    return [displayY, camera.height - displayX];
  }
  return [displayX, displayY];
}

function renderCubes(cubes, camera, bins = []) {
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
  const overlayKey = JSON.stringify([sizeKey, cubes || [], bins || [], camera?.workspace_image_corners_px || [], stale,
    selectingSpatialFrame, spatialPoints, selectingBin, binPoints]);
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
  for (const bin of bins || []) {
    if (!Array.isArray(bin.image_polygon) || bin.image_polygon.length < 3) continue;
    const points = bin.image_polygon.map(([x, y]) => rotated ? [rawHeight - y, x] : [x, y]);
    const polygon = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    polygon.setAttribute('points', points.map((point) => point.join(',')).join(' '));
    polygon.setAttribute('fill', 'rgba(114,223,224,.08)'); polygon.setAttribute('stroke', '#72dfe0');
    polygon.setAttribute('stroke-width', String(Math.max(2, displayWidth / 500)));
    overlay.append(polygon);
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', points[0][0]); label.setAttribute('y', points[0][1] - 8);
    label.setAttribute('fill', '#72dfe0'); label.setAttribute('font-size', String(Math.max(12, displayWidth / 100)));
    label.setAttribute('font-family', 'monospace'); label.textContent = `BIN ${bin.id}`;
    overlay.append(label);
  }
  const pickedPoints = selectingSpatialFrame ? spatialPoints : (selectingBin ? binPoints : []);
  pickedPoints.forEach((rawPoint, index) => {
    const point = rotated ? [rawHeight - rawPoint[1], rawPoint[0]] : rawPoint;
    const marker = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    marker.setAttribute('cx', point[0]); marker.setAttribute('cy', point[1]); marker.setAttribute('r', String(Math.max(6, displayWidth / 160)));
    marker.setAttribute('fill', '#baf56c'); marker.setAttribute('stroke', '#08100d'); marker.setAttribute('stroke-width', '3');
    overlay.append(marker);
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', point[0] + 8); label.setAttribute('y', point[1] - 8); label.setAttribute('fill', '#baf56c');
    label.setAttribute('font-size', String(Math.max(12, displayWidth / 100))); label.setAttribute('font-family', 'monospace');
    label.textContent = selectingSpatialFrame ? ['table','table','table','table','origin','+X','+Y'][index] || String(index + 1) : String(index + 1);
    overlay.append(label);
  });
  const rows = $('cubes');
  rows.replaceChildren();
  if (!(cubes || []).length) {
    const empty = document.createElement('p');
    empty.className = 'small'; empty.textContent = 'No cube detections in the current status payload.';
    rows.append(empty);
    return;
  }
  for (const cube of cubes || []) {
    const [x, y, width, height] = cube.bbox_raw_px || [];
    const hasBox = [x, y, width, height].every(Number.isFinite) && width > 0 && height > 0;
    const pixel = Array.isArray(cube.pixel_raw_px) && cube.pixel_raw_px.length >= 2 && cube.pixel_raw_px.every(Number.isFinite) ? cube.pixel_raw_px : null;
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
      const titleText = `${String(cube.colour || 'UNKNOWN').toUpperCase()} · ${cube.id || 'ID N/A'}`;
      const titleSize = Math.max(13, displayWidth / 85), coordinateSize = Math.max(11, displayWidth / 110);
      const backingWidth = Math.min(displayWidth - 8, Math.max(titleText.length * titleSize * 0.6, pos.overlay.length * coordinateSize * 0.61) + 10);
      const labelX = Math.max(4, Math.min(displayWidth - backingWidth - 4, center[0] + 10));
      const labelY = Math.max(16, center[1] - 12);
      const film = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      film.setAttribute('x', String(labelX - 4)); film.setAttribute('y', String(labelY - 13));
      film.setAttribute('width', String(backingWidth)); film.setAttribute('height', '34');
      film.setAttribute('fill', 'rgba(7, 12, 11, 0.48)');
      const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      label.setAttribute('x', String(labelX)); label.setAttribute('y', String(labelY));
      label.setAttribute('fill', '#e8f0e9'); label.setAttribute('font-size', String(titleSize));
      label.setAttribute('font-family', 'monospace'); label.setAttribute('paint-order', 'stroke'); label.setAttribute('stroke', '#08100d'); label.setAttribute('stroke-width', '2');
      label.textContent = titleText;
      const coordinates = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      coordinates.setAttribute('x', String(labelX)); coordinates.setAttribute('y', String(labelY + 16));
      coordinates.setAttribute('fill', '#e8f0e9'); coordinates.setAttribute('font-size', String(coordinateSize));
      coordinates.setAttribute('font-family', 'monospace'); coordinates.setAttribute('paint-order', 'stroke'); coordinates.setAttribute('stroke', '#08100d'); coordinates.setAttribute('stroke-width', '2');
      coordinates.textContent = pos.overlay;
      overlay.append(film, label, coordinates);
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
    const depth = cube.depth_quality?.median_confidence_code;
    const depthConfidence = document.createElement('span'); depthConfidence.textContent = `ARKit depth confidence code: ${finite(depth) ? Number(depth).toFixed(1) : 'N/A'} · valid samples ${cube.depth_quality?.valid_samples ?? 'N/A'}`; meta.append(depthConfidence);
    const visibility = document.createElement('span'); visibility.textContent = `Depth visibility: ${cube.visibility?.state || 'N/A'} · occlusion: ${cube.visibility?.occlusion || 'unknown'}`; meta.append(visibility);
    const dimensions = cube.dimensions?.status === 'partial_surface_estimate'
      ? `Partial visible-surface estimate X/Y: ${(cube.dimensions.width_camera_x_m * 1000).toFixed(0)} / ${(cube.dimensions.height_camera_y_m * 1000).toFixed(0)} mm · depth N/A`
      : cube.dimensions?.status === 'observed_surface_estimate'
      ? `Observed surface extents X/Y/Z: ${(cube.dimensions.width_x_m * 1000).toFixed(0)} / ${(cube.dimensions.depth_y_m * 1000).toFixed(0)} / ${(cube.dimensions.height_extent_m * 1000).toFixed(0)} mm (not full object dimensions)`
      : `Physical dimensions: N/A${cube.dimensions?.reason ? ` · ${cube.dimensions.reason}` : ''}`;
    const dimensionsInfo = document.createElement('span'); dimensionsInfo.textContent = dimensions; meta.append(dimensionsInfo);
    const distanceInfo = document.createElement('span');
    distanceInfo.textContent = `Camera-to-object-centre distance: ${finite(cube.distances?.camera_to_object_centre_m) ? `${(Number(cube.distances.camera_to_object_centre_m) * 1000).toFixed(0)} mm` : 'N/A'} · camera-to-visible-surface distance: ${finite(cube.distances?.camera_to_visible_surface_m) ? `${(Number(cube.distances.camera_to_visible_surface_m) * 1000).toFixed(0)} mm (measured depth)` : 'N/A'}`;
    meta.append(distanceInfo);
    const cameraSurface = cube.positions?.arkit_camera_surface_m;
    const cameraInfo = document.createElement('span');
    cameraInfo.textContent = cameraSurface && ['x', 'y', 'z'].every((axis) => finite(cameraSurface[axis]))
      ? `ARKit camera visible-surface XYZ · ${['x', 'y', 'z'].map((axis) => `${axis.toUpperCase()} ${(Number(cameraSurface[axis]) * 1000).toFixed(0)} mm`).join(' · ')}`
      : 'Camera-space surface XYZ: N/A';
    meta.append(cameraInfo);
    const pixelInfo = document.createElement('span'); pixelInfo.textContent = pixel ? `Image centre: ${pixel.map((n) => Number(n).toFixed(1)).join(', ')} px${hasBox ? ` · box ${width} × ${height} px` : ''}` : 'Image point: N/A'; meta.append(pixelInfo);
    const matchingBin = (bins || []).find((bin) => bin.colour && String(bin.colour).toLowerCase() === String(cube.colour).toLowerCase());
    const targetInfo = document.createElement('span');
    const cubeTable = cube.positions?.operator_table_surface_m;
    targetInfo.textContent = matchingBin && cubeTable && matchingBin.table_position_m
      ? `${cube.colour} → ${matchingBin.id} · table-frame surface-region distance ${Math.hypot(...['x', 'y', 'z'].map((axis) => Number(cubeTable[axis]) - Number(matchingBin.table_position_m[axis]))).toFixed(3)} m (not a motion path)`
      : 'Bin assignment / distance: N/A';
    meta.append(targetInfo);
    card.append(meta);
    const actions = document.createElement('div'); actions.className = 'object-actions';
    const planButton = document.createElement('button');
    planButton.textContent = 'Preview';
    planButton.addEventListener('click', async () => {
      try {
        const bin = (latest?.bins || []).find((item) => item.colour && item.colour.toLowerCase() === String(cube.colour).toLowerCase());
        const data = await post('/api/sorting/preview', { cube_id: cube.id, destination_bin_id: bin?.id || null });
        const distance = finite(data.distance_m) ? ` · distance ${Number(data.distance_m).toFixed(3)} m` : '';
        const reasons = (data.rejection_reasons || []).join(' ');
        setText('sort-gate', `${data.state} · ${data.cube_id || 'cube N/A'} → ${data.destination_bin_id || 'bin N/A'}${distance}. No actuation. ${reasons}`);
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
  const tableM = cube?.positions?.operator_table_surface_m;
  const table = tableM && ['x', 'y', 'z'].every((axis) => finite(tableM[axis]))
    ? Object.fromEntries(['x', 'y', 'z'].map((axis) => [axis, Number(tableM[axis]) * 1000])) : null;
  const valid = Boolean(camera?.table_frame?.valid && table);
  setText('validation-frame', valid ? 'Same frame · operator table XYZ' : '3D table coordinates unavailable');
  for (const input of [$('ref-x'), $('ref-y'), $('ref-z')]) input.disabled = !valid;
  const referenceX = $('ref-x').value === '' ? NaN : Number($('ref-x').value);
  const referenceY = $('ref-y').value === '' ? NaN : Number($('ref-y').value);
  const referenceZ = $('ref-z').value === '' ? NaN : Number($('ref-z').value);
  setText('error-x', valid && Number.isFinite(referenceX) ? `X absolute error · ${Math.abs(referenceX - table.x).toFixed(1)} mm` : 'X error · N/A');
  setText('error-y', valid && Number.isFinite(referenceY) ? `Y absolute error · ${Math.abs(referenceY - table.y).toFixed(1)} mm` : 'Y error · N/A');
  setText('error-z', valid && Number.isFinite(referenceZ) ? `Z absolute error · ${Math.abs(referenceZ - table.z).toFixed(1)} mm` : 'Z error · N/A');
  setText('validation-note', valid
    ? 'Reference and camera values use the same operator-defined 3D table frame. ARKit world coordinates and the legacy planar homography are not mixed into this comparison.'
    : 'Select a cube with a valid depth-derived table frame to compare XYZ. World points and the legacy planar homography use different coordinate contracts.');
}

function renderBins(bins) {
  const rows = $('bins');
  rows.replaceChildren();
  if (!(bins || []).length) {
    const empty = document.createElement('p'); empty.className = 'small'; empty.textContent = 'No operator-identified bins.'; rows.append(empty); return;
  }
  for (const bin of bins) {
    const row = document.createElement('div'); row.className = 'bin-row';
    const position = bin.table_position_m;
    row.textContent = `${bin.id}${bin.colour ? ` · ${bin.colour}` : ''} · observed region surface median · TABLE ${position ? ['x', 'y', 'z'].map((axis) => `${axis.toUpperCase()} ${(Number(position[axis]) * 1000).toFixed(0)} mm`).join(' · ') : 'N/A'} · confidence ${displayConfidence(bin.confidence)}`;
    rows.append(row);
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

function pointText(point, unit = 'm') {
  return point && ['x', 'y', 'z'].every((axis) => finite(point[axis]))
    ? `X ${Number(point.x).toFixed(3)} · Y ${Number(point.y).toFixed(3)} · Z ${Number(point.z).toFixed(3)} ${unit}` : 'N/A';
}

function renderStudioTelemetry(spatial) {
  const stream = spatial?.streams?.iphone || {};
  const badge = $('stream-mode');
  const mode = ['LIVE', 'REPLAY', 'STALE', 'OFFLINE'].includes(stream.mode) ? stream.mode : 'OFFLINE';
  setText('stream-mode', mode);
  badge.className = `stream-badge ${mode === 'LIVE' || mode === 'REPLAY' ? 'ok' : mode === 'STALE' ? 'warn' : 'muted'}`;
  const stamp = stream.source_timestamp || {};
  setText('spatial-timestamp', finite(stamp.value)
    ? `${stamp.clock || 'source clock'} ${Number(stamp.value).toFixed(3)} s · frame ${stream.frame_id ?? 'N/A'} · age ${finite(stream.age_s) ? `${Number(stream.age_s).toFixed(2)} s` : 'N/A'}`
    : 'Frame timestamp unavailable');

  const studioStream = spatial?.streams?.studio || {};
  const studioMode = studioStream.mode || 'OFFLINE';
  const age = finite(studioStream.age_s) ? ` · telemetry age ${Number(studioStream.age_s).toFixed(2)} s` : '';
  const human = spatial?.human_arm || {};
  const humanFresh = studioMode === 'LIVE' && human.state && human.state !== 'unavailable';
  setText('human-telemetry-state', humanFresh
    ? `${String(human.state).toUpperCase()} · ${human.source || 'Studio webcam'}${age}`
    : `${studioMode === 'STALE' ? 'STALE' : 'UNAVAILABLE'} · ${human.reason || 'Open the Code Red Human arm page and enable the webcam.'}${age}`);
  $('human-telemetry-state').className = `state-copy ${humanFresh ? 'ok' : studioMode === 'STALE' ? 'warn' : 'muted'}`;

  const svg = $('human-skeleton');
  svg.replaceChildren();
  const sides = [['left', '#72dfe0'], ['right', '#baf56c']];
  const coordinates = $('human-joints'); coordinates.replaceChildren();
  const addRow = (text) => { const row = document.createElement('div'); row.textContent = text; coordinates.append(row); };
  let visiblePoints = 0;
  for (const [side, colour] of sides) {
    const arm = human.joints?.[side] || {};
    const ids = ['shoulder', 'elbow', 'wrist'];
    const screen = ids.map((name) => arm.joints?.[name]?.image_normalized || null);
    for (let i = 0; i < 2; i += 1) {
      const a = screen[i], b = screen[i + 1];
      if (!a || !b || ![a.x, a.y, b.x, b.y].every(finite)) continue;
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', String((1 - Number(a.x)) * 100)); line.setAttribute('y1', String(Number(a.y) * 100));
      line.setAttribute('x2', String((1 - Number(b.x)) * 100)); line.setAttribute('y2', String(Number(b.y) * 100));
      line.setAttribute('stroke', colour); line.setAttribute('class', 'pose-line'); svg.append(line);
    }
    for (let i = 0; i < ids.length; i += 1) {
      const name = ids[i], joint = arm.joints?.[name] || {}, pos = joint.position_m, image = joint.image_normalized;
      if (image && finite(image.x) && finite(image.y)) {
        visiblePoints += 1;
        const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        dot.setAttribute('cx', String((1 - Number(image.x)) * 100)); dot.setAttribute('cy', String(Number(image.y) * 100));
        dot.setAttribute('r', '2.7'); dot.setAttribute('fill', colour); dot.setAttribute('class', 'pose-joint'); svg.append(dot);
      }
      addRow(`${side.toUpperCase()} ${name} · ${pointText(pos)}${finite(joint.visibility) ? ` · vis ${(Number(joint.visibility) * 100).toFixed(0)}%` : ' · vis N/A'}`);
    }
    const hand = arm.hand_image_normalized;
    addRow(`${side.toUpperCase()} hand image · ${hand && finite(hand.x) && finite(hand.y) ? `x ${Number(hand.x).toFixed(3)} · y ${Number(hand.y).toFixed(3)} normalized` : 'N/A'}`);
  }
  if (!visiblePoints) {
    svg.replaceChildren();
    const empty = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    empty.setAttribute('x', '50'); empty.setAttribute('y', '52'); empty.setAttribute('text-anchor', 'middle');
    empty.setAttribute('fill', '#899690'); empty.setAttribute('font-size', '5');
    empty.textContent = studioMode === 'STALE' ? 'STALE LANDMARKS' : 'NO CURRENT LANDMARKS'; svg.append(empty);
  }

  const g1 = spatial?.g1_simulation || {};
  const g1Fresh = studioMode === 'LIVE' && g1.state && g1.state !== 'unavailable';
  setText('g1-telemetry-state', g1Fresh
    ? `${String(g1.state).toUpperCase()} · ${g1.task_phase || 'phase N/A'}${age}`
    : `${studioMode === 'STALE' ? 'STALE' : 'UNAVAILABLE'} · ${g1.reason || 'Open the Code Red Human arm page to publish local G1 simulation telemetry.'}${age}`);
  $('g1-telemetry-state').className = `state-copy ${g1Fresh ? 'ok' : studioMode === 'STALE' ? 'warn' : 'muted'}`;
  const arms = $('g1-arms'); arms.replaceChildren();
  for (const side of ['left', 'right']) {
    const arm = g1.arms?.[side] || {};
    const card = document.createElement('div'); card.className = 'robot-arm';
    const title = document.createElement('b'); title.textContent = `${side.toUpperCase()} ARM · ${arm.state || 'unavailable'}`;
    const joints = Array.isArray(arm.joint_positions_rad) && arm.joint_positions_rad.length === 3
      ? arm.joint_positions_rad.map((value) => finite(value) ? `${(Number(value) * 180 / Math.PI).toFixed(1)}°` : 'N/A').join(' · ')
      : 'N/A';
    const values = document.createElement('div');
    values.textContent = `Yaw / pitch / elbow · ${joints}\nGripper · ${finite(arm.gripper) ? `${(Number(arm.gripper) * 100).toFixed(0)}%` : 'N/A'}\nEE · ${pointText(arm.end_effector_m)}\nTarget · ${pointText(arm.target_m)}\nPhase · ${arm.task_phase || 'N/A'}${arm.target_cube ? ` · ${arm.target_cube} cube` : ''}\nIK · ${arm.ik?.reachable == null ? 'N/A' : arm.ik.reachable ? 'reachable' : 'unreachable'}${finite(arm.ik?.residual_m) ? ` · error ${(Number(arm.ik.residual_m) * 1000).toFixed(1)} mm` : ''}`;
    card.append(title, values); arms.append(card);
  }
  setText('g1-sim-time', finite(g1.source_timestamp_s)
    ? `G1 simulation clock ${Number(g1.source_timestamp_s).toFixed(2)} s · frame ${g1.coordinate_frame?.id || 'N/A'}`
    : 'G1 simulation clock · N/A');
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
  const depthInfo = phone.depth_preview || {};
  const depthImg = $('phone-depth-feed');
  depthImg.hidden = !depthInfo.available;
  const range = Array.isArray(depthInfo.range_m) ? `${Number(depthInfo.range_m[0]).toFixed(2)}–${Number(depthInfo.range_m[1]).toFixed(2)} m (5th–95th percentile)` : 'range N/A';
  const confidenceCounts = depthInfo.confidence_counts;
  setText('depth-legend', depthInfo.available
    ? `ARKit depth · ${range} · positive samples ${depthInfo.valid_pixels} · black = invalid · confidence low/medium/high ${confidenceCounts ? `${confidenceCounts.low}/${confidenceCounts.medium}/${confidenceCounts.high}` : 'N/A'} · colors are stretched per frame`
    : phone.connected ? `No positive depth samples in preview${phone.depth_available ? ' · sensor payload present' : ' · sensor depth unavailable'}` : 'Waiting for ARKit scene depth');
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
  const tableFrame = camera.table_frame || {};
  setText('calibration-state', tableFrame.valid ? `3D valid · ${displayConfidence(tableFrame.confidence)}` : tableFrame.state === 'not_calibrated' ? '3D required' : `3D ${tableFrame.state || 'unavailable'}`);
  $('calibration-state').className = tableFrame.valid ? 'ok' : tableFrame.state === 'not_calibrated' ? 'muted' : 'warn';
  setText('spatial-cal-progress', tableFrame.valid
    ? `Valid · plane RMS ${(Number(tableFrame.residual_rms_m) * 1000).toFixed(1)} mm · expires at ${tableFrame.max_age_s}s or tracking loss`
    : `3D table frame ${tableFrame.state || 'unavailable'} · old XY homography is separate`);
  setText('pi-state', state.agent?.connected ? 'Connected · status only' : 'Not connected');
  setText('api-state', apiConnected ? 'Connected' : 'Offline');
  setText('mode-state', state.mode || 'simulated');
  setText('arm-calibration', state.calibration_complete ? 'Reported complete' : 'Not commissioned');
  $('api-state').className = apiConnected ? 'ok' : 'bad';
  const enable = $('enable-preview');
  enable.textContent = state.teleop_enabled ? 'Target preview enabled' : 'Enable simulated target preview';
  enable.disabled = Boolean(state.estop);
  if (!String($('sort-gate').textContent || '').startsWith('PREVIEW_ONLY') && !String($('sort-gate').textContent || '').startsWith('INCOMPLETE')) {
    setText('sort-gate', 'Sorting remains preview-only; physical robot reachability is unavailable and execution is disabled.');
  }
  const spatial = state.spatial || {};
  renderCubes(spatial.cubes || [], camera, spatial.bins || []);
  renderBins(spatial.bins || []);
  renderValidation(spatial.cubes || [], camera);
  renderArm(state);
  renderStudioTelemetry(state.spatial);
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
  if (data.state && typeof data.state === 'object') latest = data.state;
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
  if (!latest) return;
  const point = pointForPreview(event.clientX, event.clientY, latest.camera || {});
  if (!point) return;
  if (calibrating) {
    calibrationPoints.push(point);
    if (calibrationPoints.length >= 4) {
      calibrating = false;
      $('cal-start').textContent = 'Select four table corners';
      $('calibrate').disabled = false;
      setText('cal-progress', calibrationPoints.map((p, i) => `${i + 1}: ${p.map((v) => v.toFixed(1)).join(',')}`).join(' · '));
    } else setText('cal-progress', `${calibrationPoints.length}/4 corners selected`);
  } else if (selectingSpatialFrame) {
    spatialPoints.push(point);
    setText('spatial-cal-progress', `${spatialPoints.length}/7 · first four outline tabletop, then origin, +X, +Y`);
    if (spatialPoints.length === 7) {
      selectingSpatialFrame = false;
      $('spatial-cal-start').textContent = 'Select 3D table frame · 7 points';
      $('spatial-calibrate').disabled = false;
    }
  } else if (selectingBin) {
    binPoints.push(point);
    setText('bin-progress', `${binPoints.length} region points selected · select 3 or more, then localize`);
    $('bin-save').disabled = binPoints.length < 3;
  }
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

$('spatial-cal-start').addEventListener('click', () => {
  selectingSpatialFrame = !selectingSpatialFrame;
  spatialPoints = [];
  $('spatial-calibrate').disabled = true;
  $('spatial-cal-start').textContent = selectingSpatialFrame ? 'Cancel 3D table selection' : 'Select 3D table frame · 7 points';
  setText('spatial-cal-progress', selectingSpatialFrame
    ? 'Click 4 tabletop outline points, then origin, +X point, +Y point. Use points on the visible table.'
    : '3D table selection cancelled.');
});
$('spatial-calibrate').addEventListener('click', async () => {
  if (spatialPoints.length !== 7) return;
  try {
    const data = await post('/api/vision/table-frame', {
      table_polygon: spatialPoints.slice(0, 4), origin_pixel: spatialPoints[4],
      x_pixel: spatialPoints[5], y_pixel: spatialPoints[6],
    });
    const cal = data.calibration || {};
    setText('spatial-cal-progress', `Saved depth-fit table frame · confidence ${displayConfidence(cal.confidence)} · RMS ${(Number(cal.residual_rms_m) * 1000).toFixed(1)} mm. Re-identify bins after recalibration.`);
    spatialPoints = [];
    $('spatial-calibrate').disabled = true;
  } catch (error) { setText('spatial-cal-progress', error.message); }
});
$('bin-select').addEventListener('click', () => {
  if (!$('bin-id').value.trim()) { setText('bin-progress', 'Enter an operator bin ID first.'); return; }
  selectingBin = !selectingBin;
  binPoints = [];
  $('bin-select').textContent = selectingBin ? 'Cancel region selection' : 'Select bin region';
  $('bin-save').disabled = true;
  setText('bin-progress', selectingBin ? 'Click points around a visible bin surface/opening in the RGB image.' : 'Bin region selection cancelled.');
});
$('bin-save').addEventListener('click', async () => {
  if (binPoints.length < 3) return;
  try {
    const data = await post('/api/vision/bins', {
      id: $('bin-id').value.trim(), colour: $('bin-colour').value || null, image_polygon: binPoints,
    });
    const position = data.bin?.table_position_m;
    setText('bin-progress', position
      ? `Saved ${data.bin.id} · table XYZ ${['x', 'y', 'z'].map((axis) => `${(Number(position[axis]) * 1000).toFixed(0)} mm`).join(' / ')} · confidence ${displayConfidence(data.bin.confidence)}`
      : 'Bin saved without a table position.');
    selectingBin = false; binPoints = [];
    $('bin-select').textContent = 'Select bin region'; $('bin-save').disabled = true;
  } catch (error) { setText('bin-progress', error.message); }
});

feed.addEventListener('error', () => {
  if (latest?.phone?.connected) setText('video-waiting', 'Connected · waiting for the next landscape preview frame');
});
connectStatus();
void fetchStatus();
window.setInterval(fetchStatus, 3000);
window.setInterval(paint, 250);

