const $ = (id) => document.getElementById(id);
const overlay = $('iphone-overlay');
const palette = { red: '#ff625a', blue: '#6da8ff', green: '#72d98b', yellow: '#f1d26f' };
let socket = null;
let reconnectTimer = 0;
let previousOverlay = '';

function setText(id, value) { const element = $(id); if (element) element.textContent = value; }
function finite(value) { return value !== null && value !== '' && Number.isFinite(Number(value)); }
function mm(value) { return finite(value) ? `${(Number(value) * 1000).toFixed(0)} mm` : 'N/A'; }

function coordinateText(cube) {
  const table = cube.table_position_mm;
  if (table && ['x', 'y', 'z'].every((axis) => finite(table[axis]))) {
    return `TABLE · X ${Number(table.x).toFixed(0)} · Y ${Number(table.y).toFixed(0)} · Z ${Number(table.z).toFixed(0)} mm`;
  }
  const region = cube.world_region_m;
  if (region && ['x', 'y', 'z'].every((axis) => finite(region[axis]))) {
    return `ARKIT WORLD · X ${mm(region.x)} · Y ${mm(region.y)} · Z ${mm(region.z)}`;
  }
  const world = cube.world_surface_m;
  if (world && ['x_m', 'y_m', 'z_m'].every((axis) => finite(world[axis]))) {
    return `ARKIT WORLD · X ${mm(world.x_m)} · Y ${mm(world.y_m)} · Z ${mm(world.z_m)}`;
  }
  const planar = cube.workspace_mm;
  if (planar && finite(planar.x_mm) && finite(planar.y_mm)) {
    return `PLANAR TABLE MAP · X ${Number(planar.x_mm).toFixed(0)} · Y ${Number(planar.y_mm).toFixed(0)} mm · Z N/A`;
  }
  return '3D POSITION N/A';
}

function dimensionsText(dimensions) {
  if (dimensions?.status === 'partial_surface_estimate') return `Partial visible surface · X ${mm(dimensions.width_camera_x_m)} · Y ${mm(dimensions.height_camera_y_m)} · depth N/A`;
  if (dimensions?.status !== 'observed_surface_estimate') return 'Observed dimensions N/A · full cube size unverified';
  return `Visible surface estimate · X ${mm(dimensions.width_x_m)} · Y ${mm(dimensions.depth_y_m)} · Z extent ${mm(dimensions.height_extent_m)} · not full cube size`;
}

function renderObjects(cubes) {
  const list = $('iphone-cubes');
  list.replaceChildren();
  if (!Array.isArray(cubes) || !cubes.length) {
    const empty = document.createElement('p'); empty.className = 'phone-note'; empty.textContent = 'No current cube detections.'; list.append(empty); return;
  }
  for (const cube of cubes) {
    const card = document.createElement('div'); card.className = 'phone-cube';
    const colour = String(cube.colour || 'unknown').toLowerCase();
    card.style.setProperty('--cube', palette[colour] || '#899690');
    const head = document.createElement('b');
    head.textContent = `${colour.toUpperCase()} CUBE · ${cube.id || 'ID N/A'}`;
    const position = document.createElement('div'); position.textContent = coordinateText(cube);
    const size = document.createElement('div'); size.textContent = dimensionsText(cube.dimensions);
    const distances = document.createElement('div');
    distances.textContent = `Camera-to-centre ${finite(cube.camera_center_distance_mm) ? `${Number(cube.camera_center_distance_mm).toFixed(0)} mm · estimated` : 'N/A'} · visible surface ${finite(cube.surface_distance_mm) ? `${Number(cube.surface_distance_mm).toFixed(0)} mm · measured` : 'N/A'}`;
    const confidence = document.createElement('div');
    confidence.textContent = `RGB confidence ${finite(cube.confidence) ? `${(Number(cube.confidence) * 100).toFixed(0)}%` : 'N/A'} · depth coverage ${finite(cube.depth_quality?.coverage) ? `${(Number(cube.depth_quality.coverage) * 100).toFixed(0)}%` : 'N/A'} · visibility ${cube.visibility?.state || 'N/A'}`;
    card.append(head, position, size, distances, confidence);
    list.append(card);
  }
}

function displayBox(box, camera) {
  const [x, y, width, height] = box.map(Number);
  if (camera.display_orientation !== 'clockwise-90') return [x, y, width, height];
  return [Number(camera.height) - y - height, x, height, width];
}

function renderOverlay(cubes, camera) {
  const width = Number(camera.display_width) || 4;
  const height = Number(camera.display_height) || 3;
  overlay.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const signature = JSON.stringify([width, height, camera.display_orientation, cubes]);
  if (signature === previousOverlay) return;
  previousOverlay = signature;
  overlay.replaceChildren();
  for (const cube of cubes || []) {
    if (!Array.isArray(cube.bbox) || cube.bbox.length !== 4) continue;
    const [x, y, w, h] = displayBox(cube.bbox, camera);
    const color = palette[String(cube.colour || '').toLowerCase()] || '#d7e0e8';
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', String(x)); rect.setAttribute('y', String(y));
    rect.setAttribute('width', String(w)); rect.setAttribute('height', String(h));
    rect.setAttribute('fill', 'none'); rect.setAttribute('stroke', color);
    rect.setAttribute('stroke-width', String(Math.max(2, width / 500)));
    overlay.append(rect);
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', String(x)); label.setAttribute('y', String(Math.max(16, y - 5)));
    label.setAttribute('fill', color); label.setAttribute('font-size', String(Math.max(14, width / 70)));
    label.setAttribute('font-family', 'monospace'); label.setAttribute('paint-order', 'stroke');
    label.setAttribute('stroke', '#050707'); label.setAttribute('stroke-width', String(Math.max(3, width / 300)));
    label.textContent = `${String(cube.colour || 'UNKNOWN').toUpperCase()} · ${cube.id || 'ID N/A'}`;
    overlay.append(label);
  }
}

function render(state) {
  const phone = state.phone || {};
  const camera = state.camera || {};
  const depth = phone.depth_preview || {};
  const calibrated = Boolean(camera.table_frame?.valid);
  setText('iphone-stream-state', !phone.connected ? 'Disconnected' : phone.frames_received ? 'Connected · streaming' : 'Connected · waiting frame');
  setText('iphone-tracking-state', phone.tracking || 'N/A');
  setText('iphone-depth-state', depth.available ? `${depth.valid_pixels} positive samples` : phone.depth_available ? 'Payload present · no positive preview samples' : 'Unavailable');
  setText('iphone-frame-state', calibrated ? 'Operator table · calibrated' : 'ARKit world / planar XY · table not calibrated');
  const counts = depth.confidence_counts;
  const range = Array.isArray(depth.range_m) ? `${Number(depth.range_m[0]).toFixed(2)}–${Number(depth.range_m[1]).toFixed(2)} m` : 'range N/A';
  setText('iphone-depth-note', depth.available
    ? `Sensor depth range ${range}; fixed display scale ${Array.isArray(depth.display_range_m) ? `${Number(depth.display_range_m[0]).toFixed(2)}–${Number(depth.display_range_m[1]).toFixed(2)} m` : 'N/A'} (colors clamp outside it). Positive samples by confidence: low ${counts?.low ?? 'N/A'}, medium ${counts?.medium ?? 'N/A'}, high ${counts?.high ?? 'N/A'}.`
    : 'No positive finite depth pixels in the last preview; RGB and the raw sensor payload status are shown separately.');
  const cubes = Array.isArray(state.cubes) ? state.cubes : [];
  renderOverlay(cubes, camera);
  renderObjects(cubes);
}

function connect() {
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) return;
  socket = new WebSocket('ws://127.0.0.1:8000/ws');
  socket.onmessage = (event) => {
    try { render(JSON.parse(event.data)); } catch { /* ignore incomplete status messages */ }
  };
  socket.onclose = () => {
    window.clearTimeout(reconnectTimer);
    reconnectTimer = window.setTimeout(connect, 1000);
  };
  socket.onerror = () => socket.close();
}

connect();
