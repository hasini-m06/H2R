// 2D to 3D Pipeline console: upload, clip list with live status, pipeline rail, quality gates,
// and a rotatable 3D reconstruction. Talks only to the endpoints in finale/server.py.
const $ = (id) => document.getElementById(id);
const STAGES = [
  ["ingest", "Ingest"], ["mocap", "Mocap"], ["retarget", "Retarget"],
  ["sim_track", "Track"], ["export", "Demo"],
];
const BONES = [
  ["pelvis", "torso"],
  ["pelvis", "l_knee"], ["l_knee", "l_ankle"],
  ["pelvis", "r_knee"], ["r_knee", "r_ankle"],
  ["torso", "l_elbow"], ["l_elbow", "l_wrist"],
  ["torso", "r_elbow"], ["r_elbow", "r_wrist"],
];
const state = { clips: [], current: null, keypoints: null, azimuth: 0.6, frame: 0, timer: null };

// Status line shown in a main panel while its stage has not produced the file yet.
const STAGE_LABEL = { ingest: "Ingest", mocap: "Mocap", retarget: "Retarget", sim_track: "Track", export: "Demo" };
function stageText(clip, stage) {
  const st = (clip.status || {})[stage] || {};
  const state = st.state || "not started";
  return `${STAGE_LABEL[stage] || stage}: ${state}${st.message ? " — " + st.message : ""}`;
}
function placeholder(fig, text) {
  let p = fig.querySelector(".ph");
  if (!p) { p = document.createElement("div"); p.className = "ph hint"; fig.appendChild(p); }
  p.textContent = text;
  p.hidden = !text;
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
const fmt = (n, d = 2) => (typeof n === "number" && isFinite(n) ? n.toFixed(d) : "—");

function mocapState(c) {
  return c.status && c.status.mocap ? c.status.mocap.state : "pending";
}
const UNFINISHED = ["pending", "queued", "running"];
function unfinished(c) {
  const vals = Object.values(c.status || {});
  return vals.length === 0 || vals.some((v) => UNFINISHED.includes(v.state));  // no status yet = still starting
}
function statusSignature(c) {
  return JSON.stringify(Object.entries(c.status || {}).map(([k, v]) => [k, v.state]));
}

function pillFor(c) {
  const s = mocapState(c);
  const label = { done: "done", failed: "failed", waiting: "waiting", pending: "queued", queued: "queued", running: "running" }[s] || s;
  const cls = s === "done" ? "done" : s === "failed" ? "failed" : s === "waiting" ? "waiting" : "running";
  return `<span class="pill ${cls}">${label}</span>`;
}

async function refresh() {
  try {
    state.clips = await api("/clips");
    $("server-dot").className = "dot ok";
    $("server-text").textContent = "server ok";
  } catch (err) {
    $("server-dot").className = "dot bad";
    $("server-text").textContent = "server unreachable";
    return;
  }
  $("clip-count").textContent = state.clips.length;
  $("clip-list").innerHTML = state.clips.length
    ? state.clips.map((c) => `
      <div class="clip ${c.clip_id === state.current ? "active" : ""}" data-id="${c.clip_id}">
        <div class="title">${c.original_name}</div>
        <div class="meta">${c.height_m ? c.height_m.toFixed(2) + " m" : "height not set"} · ${new Date(c.created * 1000).toLocaleTimeString()}</div>
        ${pillFor(c)}
      </div>`).join("")
    : `<div class="hint">No clips yet. Drop a video above.</div>`;
  document.querySelectorAll(".clip").forEach((el) => el.addEventListener("click", () => openClip(el.dataset.id)));
}

function renderStages(status) {
  $("stages").innerHTML = STAGES.map(([key, label]) => {
    const s = status && status[key];
    const cls = s ? s.state : "todo";
    const note = s ? s.state.replace("_", " ") : "not reached";
    return `<li class="${cls}"><span class="sdot"></span><span>${label}</span><small>${note}</small></li>`;
  }).join("");
}

function gateRow(name, g, report) {
  const lim = report.limits || {};
  if (name === "finite") {
    return `<div class="gate ${g.pass ? "" : "fail"}"><div class="top"><span>Finite values</span><b>${g.pass ? "ok" : "NaN"}</b></div></div>`;
  }
  if (name === "duration") {
    const ratio = Math.min(g.value / (lim.min_seconds || 1), 1);
    return `<div class="gate ${g.pass ? "" : "fail"}"><div class="top"><span>Length</span><b>${fmt(g.value, 1)} s</b></div>
      <div class="bar"><i style="width:${ratio * 100}%"></i></div><div class="lim">min ${lim.min_seconds} s</div></div>`;
  }
  if (name === "jitter") {
    const ratio = Math.min(g.value / (lim.max_jitter_mm || 1), 1.5) / 1.5;
    const raw = typeof report.raw_jitter_mm === "number" ? ` · raw ${fmt(report.raw_jitter_mm, 1)} mm` : "";
    return `<div class="gate ${g.pass ? "" : "fail"}"><div class="top"><span>Jitter</span><b>${fmt(g.value, 1)} mm</b></div>
      <div class="bar"><i style="width:${ratio * 100}%"></i></div><div class="lim">max ${lim.max_jitter_mm} mm${raw}</div></div>`;
  }
  if (name === "foot_skate") {
    if (g.value === null || g.value === undefined) {
      return `<div class="gate skip"><div class="top"><span>Foot skate</span><b>n/a</b></div><div class="lim">${g.reason || ""}</div></div>`;
    }
    const ratio = Math.min(g.value / (lim.max_skate_mps || 1), 1.5) / 1.5;
    return `<div class="gate ${g.pass ? "" : "fail"}"><div class="top"><span>Foot skate</span><b>${fmt(g.value, 3)} m/s</b></div>
      <div class="bar"><i style="width:${ratio * 100}%"></i></div><div class="lim">max ${lim.max_skate_mps} m/s</div></div>`;
  }
  return "";
}

function renderInspector(clip, report) {
  $("inspector").hidden = false;
  $("i-name").textContent = clip.original_name;
  $("i-height").textContent = clip.height_m ? `${clip.height_m.toFixed(2)} m` : "not set";
  $("i-est").textContent = report && report.height_est_m_before_scale ? `${fmt(report.height_est_m_before_scale)} m` : "—";
  $("i-scale").textContent = report && report.scale ? `×${fmt(report.scale, 3)}` : "—";
  $("i-backend").textContent = report && report.backend ? report.backend : (clip.status && clip.status.mocap && clip.status.mocap.state === "waiting" ? "waiting for export" : "RGB MoCap");
  renderStages(clip.status);

  if (!report) {
    $("gates").innerHTML = `<div class="hint">No quality report yet.</div>`;
    $("notes").textContent = clip.status && clip.status.mocap ? clip.status.mocap.message : "";
    return;
  }
  if (report.error) {
    $("gates").innerHTML = `<div class="gate fail"><div class="top"><span>Error</span></div><div class="lim">${report.error}</div></div>`;
  } else {
    $("gates").innerHTML = Object.entries(report.gates).map(([k, g]) => gateRow(k, g, report)).join("");
  }
  $("notes").textContent = report.note || "";
}

async function openClip(id) {
  state.current = id;
  const clip = state.clips.find((c) => c.clip_id === id) || (await api(`/clips/${id}`));
  $("empty").hidden = true;
  $("workspace").hidden = false;
  $("src-video").src = `/clips/${id}/video`;
  // Only the panels whose file exists get a source; the rest are hidden, so nothing requests a missing file.
  const outs = await api(`/clips/${id}/outputs`).catch(() => ({}));
  const panels = {
    "render-skel": "render/skeleton.mp4", "render-check": "render/check.mp4",
    "gemx-overlay": "gemx/mesh_overlay.mp4", "gemx-mesh": "gemx/mesh_turntable.mp4", "gemx-tex": "gemx/mesh_textured.mp4",
    "rgb-overlay": "rgbmocap/mesh_overlay.mp4", "rgb-mesh": "rgbmocap/mesh_turntable.mp4",
    "robot-demo": "robot/robot_demo.mp4",
    "physics-demo": "track/physics_demo.mp4",
  };
  await showTrack(clip, id, outs);
  // Main panels (Source, RGB overlay, 3D body, robot) always stay on screen; while a file is missing they show the stage state.
  const bodyReady = !!outs["rgbmocap/body.glb"];
  $("body3d").hidden = !bodyReady;
  $("body3d-controls").hidden = !bodyReady;
  placeholder($("body3d-panel"), bodyReady ? "" : stageText(clip, "mocap"));
  if (bodyReady) { window.pendingBody = id; if (window.viewer3d) window.viewer3d.load(id); }
  const main = { "rgb-overlay": ["rgbmocap/mesh_overlay.mp4", "mocap"], "robot-demo": ["robot/robot_demo.mp4", "retarget"],
                 "physics-demo": ["track/physics_demo.mp4", "sim_track"] };
  for (const [elId, route] of Object.entries(panels)) {
    const el = $(elId);
    const fig = el.closest("figure");
    if (outs[route]) { el.src = `/clips/${id}/${route}`; el.hidden = false; fig.hidden = false; placeholder(fig, ""); }
    else if (main[elId]) { el.removeAttribute("src"); el.load(); el.hidden = true; fig.hidden = false; placeholder(fig, stageText(clip, main[elId][1])); }
    else { el.removeAttribute("src"); el.load(); fig.hidden = true; }
  }
  $("src-video").hidden = false;
  placeholder($("src-video").closest("figure"), "");
  if (outs["gemx/metrics.json"]) {
    const m = await api(`/clips/${id}/gemx/metrics.json`).catch(() => null);
    $("gemx-metrics").textContent = m
      ? `GEM-X: ${m.frames} frames, ${m.joint_count} joints, ${m.vertex_count} mesh vertices\nreprojection vs detections: median ${m.reproj_px_median.toFixed(1)} px, p90 ${m.reproj_px_p90.toFixed(1)} px (mirrored: ${m.mirror_check_px_median.toFixed(1)} px)`
      : "GEM-X has not run for this clip.";
  } else {
    $("gemx-metrics").textContent = "GEM-X has not run for this clip.";
  }
  let report = null;
  try { report = await api(`/clips/${id}/report`); } catch (_) { report = null; }
  renderInspector(clip, report);
  try {
    state.keypoints = await api(`/clips/${id}/keypoints`);
    $("frame").max = state.keypoints.frames.length - 1;
    state.frame = 0;
  } catch (_) {
    state.keypoints = null;
  }
  draw();
  refresh();
}

// Orthographic view, rotated about the vertical axis. Z is up on screen.
function project(p, az) {
  const x = p[0] * Math.cos(az) - p[1] * Math.sin(az);
  const y = p[0] * Math.sin(az) + p[1] * Math.cos(az);
  return { sx: x, sy: -p[2], depth: y };
}

function drawMessage(text) {
  const c = $("skeleton"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = "#4a4a55"; g.font = "13px Inter, sans-serif"; g.textAlign = "center";
  g.fillText(text, c.width / 2, c.height / 2);
}

function draw() {
  const c = $("skeleton"), g = c.getContext("2d");
  if (!state.keypoints) { drawMessage("no 3D motion for this clip yet"); $("frame-label").textContent = ""; return; }
  g.clearRect(0, 0, c.width, c.height);
  const { names, frames, fps } = state.keypoints;
  const pts = frames[state.frame];
  const idx = Object.fromEntries(names.map((n, i) => [n, i]));
  const origin = pts[idx.pelvis] || [0, 0, 0];
  const proj = {};
  for (const n of names) {
    const p = pts[idx[n]];
    proj[n] = project([p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]], state.azimuth);
  }
  const scale = Math.min(c.width, c.height) / 2.4; // pixels per metre, shows about 2.4 m of height
  const cx = c.width / 2, cy = c.height * 0.7;
  const to = (q) => [cx + q.sx * scale, cy + q.sy * scale];

  // Floor line at the lowest ankle.
  const floorZ = Math.min(...names.filter((n) => n.endsWith("ankle")).map((n) => pts[idx[n]][2] - origin[2]));
  const gy = cy - floorZ * scale;
  g.strokeStyle = "#22222a"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(24, gy); g.lineTo(c.width - 24, gy); g.stroke();

  g.strokeStyle = "#ececf0"; g.lineWidth = 3; g.lineCap = "round";
  for (const [a, b] of BONES) {
    if (!proj[a] || !proj[b]) continue;
    const [x1, y1] = to(proj[a]), [x2, y2] = to(proj[b]);
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
  }
  for (const n of names) {
    const [x, y] = to(proj[n]);
    g.fillStyle = n === "pelvis" ? "#7ee2a8" : "#ececf0";
    g.beginPath(); g.arc(x, y, 4.5, 0, Math.PI * 2); g.fill();
  }
  $("frame-label").textContent = `${state.frame + 1}/${frames.length} · ${(state.frame / fps).toFixed(2)} s`;
  $("frame").value = state.frame;
}

function togglePlay() {
  if (state.timer) { clearInterval(state.timer); state.timer = null; $("play").textContent = "Play"; return; }
  if (!state.keypoints) return;
  $("play").textContent = "Pause";
  state.timer = setInterval(() => {
    state.frame = (state.frame + 1) % state.keypoints.frames.length;
    draw();
  }, 1000 / state.keypoints.fps);
}

function setupViewer() {
  const c = $("skeleton");
  let dragging = false, lastX = 0;
  c.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; c.setPointerCapture(e.pointerId); });
  c.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    state.azimuth += (e.clientX - lastX) * 0.01;
    lastX = e.clientX;
    draw();
  });
  c.addEventListener("pointerup", () => { dragging = false; });
  $("frame").addEventListener("input", (e) => { state.frame = Number(e.target.value); draw(); });
  $("play").addEventListener("click", togglePlay);
}

function setupUpload() {
  const drop = $("drop"), input = drop.querySelector("input");
  input.addEventListener("change", () => {
    $("drop-title").textContent = input.files[0] ? input.files[0].name : "Drop a video here";
  });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files[0]) { input.files = e.dataTransfer.files; input.dispatchEvent(new Event("change")); }
  });
  $("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!input.files[0]) { $("upload-msg").textContent = "Choose a video first."; return; }
    $("upload-msg").textContent = "Uploading…";
    try {
      const form = new FormData(e.target);
      if (!form.get("height_m")) form.delete("height_m");  // empty means: estimate the size from the video
      const res = await api("/clips", { method: "POST", body: form });
      $("upload-msg").textContent = "Uploaded. Processing…";
      input.value = "";
      $("drop-title").textContent = "Drop a video here";
      await refresh();
      openClip(res.clip_id);
    } catch (err) {
      $("upload-msg").textContent = `Upload failed: ${err.message}`;
    }
  });
}

setupUpload();
// Track: the Train/Stop controls, the training progress line and the verdict. Progress text never reloads videos.
async function showTrack(clip, id, outs) {
  const st = (clip.status || {}).sim_track || {};
  const running = st.state === "running" || st.state === "queued";
  $("train").disabled = running;
  $("stop").hidden = !running;
  let line = st.message || "";
  if (outs["track/verdict.json"]) {
    const v = await api(`/clips/${id}/track/verdict.json`).catch(() => null);
    if (v) line = `${v.verdict}: ${v.text}${v.checkpoint ? " (checkpoint " + v.checkpoint + ")" : ""}`;
  }
  $("i-train").textContent = line || "not trained yet: press Train";
}
$("train").addEventListener("click", async () => {
  if (!state.current) return;
  try {
    await api(`/clips/${state.current}/train?iterations=${Number($("iters").value)}&save_every=100`, { method: "POST" });
  } catch (err) {
    $("i-train").textContent = err.message;
  }
  lastState = null;
  refresh();
});
$("stop").addEventListener("click", async () => {
  if (!state.current) return;
  try { await api(`/clips/${state.current}/stop`, { method: "POST" }); } catch (err) { $("i-train").textContent = err.message; }
  refresh();
});
$("rerun").addEventListener("click", async () => {
  if (!state.current) return;
  await api(`/clips/${state.current}/run`, { method: "POST" });
  lastState = null;  // the poll will reload the clip as the stages change
  refresh();
});
setupViewer();
refresh();
// Keep the list current while anything runs. Reload the open clip only when its state changes,
// so playback and scrubbing are not reset by the poll.
let lastState = null;
// Build check: when the server's files change (a new version was deployed), reload, unless a file is waiting in the form.
let build = null;
setInterval(async () => {
  const b = await fetch("/build").then((r) => r.json()).catch(() => null);
  if (b) {
    if (build !== null && b.build !== build && !(document.querySelector("#upload-form input[type=file]") || {}).files?.length) {
      location.reload();
      return;
    }
    build = b.build;
  }
  await refresh();  // always: a Train run needs live updates, not only while something is unfinished
  const cur = state.clips.find((c) => c.clip_id === state.current);
  // Training progress only changes the text line; the videos are not reloaded.
  const tr = cur && cur.status && cur.status.sim_track;
  if (tr && (tr.state === "running" || tr.state === "queued")) $("i-train").textContent = tr.message || "";
  if (cur && statusSignature(cur) !== lastState) {
    lastState = statusSignature(cur);
    openClip(state.current);
  }
}, 4000);
