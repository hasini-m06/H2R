// Human-arm teleoperation: maps a tracked human arm (MediaPipe Pose world landmarks, metres) onto the
// G1's hand targets, and a policy that feeds those targets into the normal physics episode loop.
// Segment mapping: the robot's upper arm and forearm each take the direction of yours, and the hand target is
// where that puts the G1's grasp point. (The G1's segments are 0.18 + 0.37 m, a person's about 0.28 + 0.25, so
// aiming at a scaled wrist position could not keep both directions.) The hand-only view scales by arm length.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const R = () => CR.robot, W = () => CR.world;

  const POSE = { left: { shoulder: 11, elbow: 13, wrist: 15 }, right: { shoulder: 12, elbow: 14, wrist: 16 } };
  const ROBOT_ARM = 0.48; // G1 shoulder -> grasp point at full useful reach (m)
  const READY = { left: { x: 0.14, y: 0.88, z: 0.2 }, right: { x: -0.14, y: 0.88, z: 0.2 } }; // robot ready pose
  const REACH = 0.54; // targets are kept inside this distance from the robot shoulder
  // G1 arm from core/g1.js: shoulder roll centre relative to the sim shoulder (x outward), shoulder -> elbow, elbow -> wrist,
  // and wrist -> grasp point along the fingers and toward the palm side.
  const G1_ARM = { out: 0.041, down: 0.003, upper: 0.184, fore: 0.184, hand: 0.1965, palm: 0.045 };
  const ROOM = 0.02; // m the hand target may be moved before the wrist stops copying yours
  // One Euro filter (Casiez 2012): heavy while still (tracking noise), light on fast motion (less lag), at any frame rate.
  // still: cut-off (Hz) at rest; fast: Hz added per unit of speed; speed: cut-off for the speed itself.
  const SMOOTH = { point: { still: 0.6, fast: 22, speed: 1 }, direction: { still: 0.6, fast: 8, speed: 1 }, palm: { still: 0.6, fast: 0.5, speed: 1 }, share: { still: 0.5, fast: 0, speed: 1 } }; // in m; the rest for unit vectors
  const HAND_HOLD = 0.4; // s the wrist and fingers keep their pose when the hand detector loses the hand
  const HAND_GAP = 0.11; // m between the two hand targets, so the hands do not pass through each other
  // hand targets beside the torso are moved in front of it: within x of the midline to at least z, and a hand that
  // has crossed inboard of its own shoulder comes forward by as much as it has crossed (up to front), so the
  // forearm goes around the chest instead of through it; a crossed arm also stops short of straight (bend per metre
  // crossed, at most maxBend) so the elbow has room to go in front
  const TORSO = { x: 0.14, minY: 0.74, maxY: 1.25, z: 0.1, front: 0.16, bend: 0.3, maxBend: 0.12 };
  const GRIP = { closeAt: 0.35, openAt: 0.55 }; // pinch hysteresis, same as the Teach view
  const CLEAR = 0.01; // the hand never goes below a cube's centre height + this over the table

  const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
  const len = (v) => Math.hypot(v.x, v.y, v.z);

  // MediaPipe world (x to the image right, y down, z away from the camera) for a person facing the camera
  // -> robot frame (x = robot's left, y up, z forward). The person's left is the image right, so x maps
  // straight across; moving a hand toward the camera moves the robot hand forward.
  // Full depth gain: shrinking one axis would bend the arm direction away from yours (smoothing handles the noise).
  const toRobotDelta = (d) => ({ x: d.x, y: -d.y, z: -d.z });

  // ---- your body in the robot's frame ----
  // createBody() -> (world, image, size) -> the same landmarks, corrected in two steps:
  // 1. Arm depth. In the picture the tracked arm is a few degrees off, but the tracker's forearm depth is mostly habit: about
  //    the same for a hanging and a reaching arm. How short a bone of known length looks gives its depth instead (Taylor
  //    2000, here with perspective); the expected depth settles which way it points when that is unclear.
  //    An arm hanging straight down is the weak case: it is still read as reaching forward a little.
  // 2. Upright. The robot's torso is upright, so your arms are read relative to your own torso, not to the camera: a
  //    camera that looks down (or a turned body) would otherwise turn "down" into "forward". Used even when the hips
  //    are out of the picture: the tracker's guess of them is closer to the truth than calling the camera level.
  const UP_RATE = 0.05, LENGTH_AVG = 0.05; // per tracked frame
  const TORSO_LEAN = 8 * (Math.PI / 180); // the tracker tips an upright torso this much away from the camera
  const MAX_TILT = 40 * (Math.PI / 180); // of the camera; more is a bent body or a bad guess
  // m: search step, trust in the bone length, trust in the expected depth of elbow and wrist. A wrist is expected at 0.55 of
  // what the tracker says plus 5 cm toward the camera (fitted with tools/human_arm_eval on five clips of one person).
  const DEPTH = { step: 0.005, length: 0.035, elbow: 0.046, wrist: 0.04, share: 0.55, reach: -0.05 };
  const COORDS = ['x', 'y', 'z'];
  const unit3 = (v) => { const n = Math.hypot(...v) || 1; return v.map((c) => c / n); };

  // Where the tracked body stands in front of the camera: the shift that best puts shoulders and hips on their pixels.
  function bodyShift(world, rays) {
    const M = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    for (const i of [11, 12, 23, 24]) for (const k of [0, 1]) {
      const row = [k === 0 ? 1 : 0, k === 1 ? 1 : 0, -rays[i][k]], rhs = rays[i][k] * world[i].z - world[i][COORDS[k]];
      for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) M[r][c] += row[r] * row[c]; M[r][3] += row[r] * rhs; }
    }
    for (let i = 0; i < 3; i++) {
      if (Math.abs(M[i][i]) < 1e-9) return null;
      for (let j = 0; j < 3; j++) if (j !== i) { const k = M[j][i] / M[i][i]; for (let c = i; c < 4; c++) M[j][c] -= k * M[i][c]; }
    }
    return M.map((r, i) => r[3] / r[i]);
  }

  function correctArms(world, image, size, lengths) {
    const f = FOCAL * Math.max(size.w, size.h), rays = image.map((p) => [(p.x * size.w - size.w / 2) / f, (p.y * size.h - size.h / 2) / f, 1]);
    const shift = bodyShift(world, rays);
    if (!shift || !(world[11].z + shift[2] > 0.2) || !(world[12].z + shift[2] > 0.2)) return world;
    const out = world.slice(), at = (i, z) => rays[i].map((c) => c * z);
    for (const side of R().ARMS) {
      const j = POSE[side], L = lengths[side], depth = (a, b) => world[b].z - world[a].z;
      const bones = [[j.shoulder, j.elbow, 'elbow', depth(j.shoulder, j.elbow)], [j.elbow, j.wrist, 'wrist', DEPTH.share * depth(j.elbow, j.wrist) + DEPTH.reach]];
      let from = at(j.shoulder, world[j.shoulder].z + shift[2]);
      for (const [a, b, name, expected] of bones) {
        const seen = len(sub(world[b], world[a]));
        L[name] = L[name] ? L[name] + LENGTH_AVG * (seen - L[name]) : seen;
        let best = Infinity, to = null;
        for (let dz = -L[name]; dz <= L[name]; dz += DEPTH.step) {
          const p = at(b, from[2] + dz), long = Math.hypot(p[0] - from[0], p[1] - from[1], dz);
          const cost = ((long - L[name]) / DEPTH.length) ** 2 + ((dz - expected) / DEPTH[name]) ** 2;
          if (cost < best) [best, to] = [cost, p];
        }
        out[b] = { ...world[b], ...Object.fromEntries(COORDS.map((k, i) => [k, out[a][k] + to[i] - from[i]])) };
        from = to;
      }
    }
    return out;
  }

  function createBody() {
    const lengths = { left: {}, right: {} };
    let up = null;
    function look(raw, image, size) {
      if (!raw || !image || ![11, 12, 13, 14, 15, 16, 23, 24].every((i) => raw[i] && image[i])) return raw;
      const mid = (i, j) => COORDS.map((k) => (raw[i][k] + raw[j][k]) / 2), hips = mid(23, 24), t = mid(11, 12).map((v, i) => v - hips[i]);
      const tall = Math.hypot(t[1], t[2]), pitch = Math.min(MAX_TILT, Math.max(-MAX_TILT, Math.atan2(t[2], -t[1]) + TORSO_LEAN));
      const torso = unit3([t[0], -tall * Math.cos(pitch), tall * Math.sin(pitch)]);
      up = up ? unit3(up.map((v, i) => v + UP_RATE * (torso[i] - v))) : torso;
      const world = correctArms(raw, image, size, lengths);
      const line = COORDS.map((k) => world[11][k] - world[12][k]), along = line.reduce((a, v, i) => a + v * up[i], 0);
      const x = unit3(line.map((v, i) => v - along * up[i])), y = up.map((v) => -v), z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
      const on = (p, a) => p.x * a[0] + p.y * a[1] + p.z * a[2];
      look.turn = (p) => ({ ...p, x: on(p, x), y: on(p, y), z: on(p, z) });
      return world.map(look.turn);
    }
    look.turn = (p) => p; // camera -> your torso, as of the last frame; also for hand landmarks
    return look;
  }

  function armGeometry(world, side) {
    const j = POSE[side], s = world[j.shoulder], e = world[j.elbow], w = world[j.wrist];
    if (!s || !e || !w) return null;
    return { shoulder: s, elbow: e, wrist: w, length: len(sub(e, s)) + len(sub(w, e)) };
  }

  // Works before Calibrate: a typical adult shoulder-to-wrist length, refined live while the arm is in view.
  const TYPICAL_ARM = 0.55; // m
  const defaultCalib = () => ({ left: { length: TYPICAL_ARM }, right: { length: TYPICAL_ARM } });
  const LENGTH_RATE = 0.05; // per tracked frame
  function refineLength(calib, world, side) {
    const g = armGeometry(world, side);
    if (!g || g.length < 0.2 || g.length > 0.9) return calib;
    const c = calib[side];
    return { ...calib, [side]: { ...c, length: c.length + LENGTH_RATE * (g.length - c.length) } };
  }

  // Calibration stores each arm's length (upper arm + forearm); any pose works as long as the arm is in view.
  function calibrate(world) {
    const out = {};
    for (const side of R().ARMS) {
      const g = armGeometry(world, side);
      if (!g || g.length < 0.2) throw new Error(`calibrate: the ${side} arm is not clearly visible`);
      out[side] = { length: g.length };
    }
    return out;
  }

  // Keep the target reachable and out of the table: inside REACH of the shoulder, and over the table
  // never lower than a cube's centre (so the fingers stay above the tabletop).
  function clampTarget(side, p) {
    const s = R().SHOULDER[side], T = W().TABLE;
    const beside = p.y > TORSO.minY && p.y < TORSO.maxY, inward = Math.sign(s.x) * (s.x - p.x);
    let z = p.z;
    if (beside && inward > 0) z = Math.max(z, s.z + Math.min(TORSO.front, inward));
    if (beside && Math.abs(p.x) < TORSO.x) z = Math.max(z, TORSO.z);
    let d = sub({ x: p.x, y: p.y, z }, s);
    const n = len(d);
    const reach = REACH - (beside ? Math.min(TORSO.maxBend, Math.max(0, inward) * TORSO.bend) : 0);
    if (n > reach) d = { x: (d.x * reach) / n, y: (d.y * reach) / n, z: (d.z * reach) / n };
    const q = { x: s.x + d.x, y: s.y + d.y, z: s.z + d.z };
    const overTable = q.z > T.minZ - 0.03 && Math.abs(q.x) < T.maxX;
    if (overTable) q.y = Math.max(q.y, T.top + W().CUBE / 2 - CLEAR);
    return q;
  }

  // Keep the two hand targets HAND_GAP apart by moving each sideways, back to its own side.
  function separate(left, right) {
    const d = sub(left, right), gap = Math.hypot(d.y, d.z);
    const need = gap >= HAND_GAP ? 0 : Math.sqrt(HAND_GAP * HAND_GAP - gap * gap) - d.x;
    if (need <= 0) return [left, right];
    return [{ ...left, x: left.x + need / 2 }, { ...right, x: right.x - need / 2 }];
  }

  const unit = (v) => { const n = len(v) || 1; return { x: v.x / n, y: v.y / n, z: v.z / n }; };

  // One arm's robot hand target: the G1's own segment lengths along your upper arm, forearm and hand.
  // hand = { finger, palm } directions; without it the wrist is straight and the palm faces inward.
  function reachOf(g, side, hand) {
    const u = unit(toRobotDelta(sub(g.elbow, g.shoulder))), f = unit(toRobotDelta(sub(g.wrist, g.elbow)));
    const s = R().SHOULDER[side], out = Math.sign(s.x), A = G1_ARM;
    const { finger, palm } = hand || { finger: f, palm: unit({ x: -out + out * f.x * f.x, y: out * f.x * f.y, z: out * f.x * f.z }) }; // inward, square to the forearm
    const at = (k) => s[k] + A.upper * u[k] + A.fore * f[k] + A.hand * finger[k] + A.palm * palm[k];
    return { x: at('x') + out * A.out, y: at('y') - A.down, z: at('z') };
  }
  function retargetArm(world, calib, side, hand, share = 1) {
    const g = armGeometry(world, side);
    if (!g || !calib || !calib[side]) return null;
    const straight = reachOf(g, side), bent = hand && share > 0 ? reachOf(g, side, hand) : straight, mix = (k) => straight[k] + share * (bent[k] - straight[k]);
    return clampTarget(side, { x: mix('x'), y: mix('y'), z: mix('z') });
  }
  // How far (0..1) the wrist can copy yours: not at all where the table or the chest already moves the hand, because
  // bending the wrist there would push the elbow off your pose instead.
  function wristRoom(world, side, hand) {
    const g = armGeometry(world, side), p = reachOf(g, side, hand), moved = len(sub(clampTarget(side, p), p));
    return Math.min(1, Math.max(0, 1.5 - moved / ROOM));
  }

  // An arm is followed only while its shoulder, elbow and wrist are actually in view (image-landmark visibility).
  // Pose world landmarks still "guess" an arm that is out of frame; driving the robot from that guess makes it
  // do things you are not doing, so a hidden arm relaxes to the robot's rest pose instead.
  const MIN_VISIBILITY = 0.3; // MediaPipe's visibility for a wrist at the bottom of a laptop frame is often 0.3-0.6
  // Pose also reports high visibility for joints it places outside the picture (a body cut off at the chest),
  // so a joint only counts when it is inside the frame too.
  const FRAME_MARGIN = 0.02;
  const inFrame = (p) => p.x > FRAME_MARGIN && p.x < 1 - FRAME_MARGIN && p.y > FRAME_MARGIN && p.y < 1 - FRAME_MARGIN;
  function armVisible(image, side) {
    const j = POSE[side];
    return !!image && [j.shoulder, j.elbow, j.wrist].every((i) => image[i] && (image[i].visibility ?? 1) >= MIN_VISIBILITY && inFrame(image[i]));
  }

  // ---- hand-driven arm (close webcam: head, shoulders and hands in view, elbows often not) ----
  // Pinhole geometry from known sizes: shoulder width gives the shoulders' distance from the camera, the hand's
  // apparent size gives the hand's distance, and the image offset at each distance gives the rest of the 3D vector.
  const SHOULDER_WIDTH = 0.33; // m between MediaPipe's shoulder landmarks (a little inside the true shoulder width)
  const PALM = { length: 0.095, width: 0.075 }; // m: wrist -> middle knuckle, index knuckle -> pinky knuckle
  const FOCAL = 0.75; // focal length / image width, a typical ~67 degree laptop webcam

  const shouldersSeen = (image) => !!image && [11, 12].every((i) => image[i] && (image[i].visibility ?? 1) >= MIN_VISIBILITY && inFrame(image[i]));

  // A detected hand belongs to the arm whose tracked wrist it sits on, so it stays with that arm when it crosses the
  // body; with no wrist nearby, to the person's side of the midline (unmirrored image: their left is image right).
  const WRIST_NEAR = 0.15; // of the picture
  function assignHands(image, hands) {
    const out = { left: null, right: null };
    if (!image || !hands) return out;
    const mid = (image[11].x + image[12].x) / 2;
    const gap = (lm, side) => {
      const w = image[POSE[side].wrist];
      return w && (w.visibility ?? 1) >= MIN_VISIBILITY && inFrame(w) ? Math.hypot(lm[0].x - w.x, lm[0].y - w.y) : Infinity;
    };
    for (const lm of hands) {
      let side = lm[0].x > mid ? 'left' : 'right';
      const near = gap(lm, 'left') < gap(lm, 'right') ? 'left' : 'right';
      if (gap(lm, near) < WRIST_NEAR) side = out[near] ? (near === 'left' ? 'right' : 'left') : near;
      if (!out[side]) out[side] = lm;
    }
    return out;
  }

  // Hand landmarks + pose shoulders (normalised image coords) -> robot hand target. size = { w, h } in pixels.
  function handTarget(image, hand, side, size, calib) {
    if (!shouldersSeen(image) || !hand) return null;
    const px = (p) => ({ x: p.x * size.w, y: p.y * size.h }), d2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
    const f = FOCAL * size.w, c = { x: size.w / 2, y: size.h / 2 };
    const sL = px(image[11]), sR = px(image[12]), shoulderPx = d2(sL, sR);
    const palmPx = Math.max(d2(px(hand[0]), px(hand[9])) / PALM.length, d2(px(hand[5]), px(hand[17])) / PALM.width); // px per metre at the hand
    if (shoulderPx < 10 || palmPx < 1) return null;
    const ds = (f * SHOULDER_WIDTH) / shoulderPx, dh = f / palmPx; // camera -> shoulders, camera -> hand (m)
    const at = (p, depth) => ({ x: ((p.x - c.x) / f) * depth, y: ((p.y - c.y) / f) * depth, z: depth });
    const s = at(side === 'left' ? sL : sR, ds), h = at(px(hand[0]), dh);
    const scale = ROBOT_ARM / Math.max(0.3, (calib && calib[side] && calib[side].length) || TYPICAL_ARM);
    const v = toRobotDelta(sub(h, s)), rs = R().SHOULDER[side];
    return clampTarget(side, { x: rs.x + v.x * scale, y: rs.y + v.y * scale, z: rs.z + v.z * scale });
  }
  const restTarget = (side) => R().fk(side, R().homeQ(side)).ee;

  // ---- table control: the hand moves the robot hand over the table like a mouse ----
  // Left/right in the picture = left/right on the table; raising the hand = reaching farther across it. Both are
  // measured in shoulder widths, so they don't depend on how far you sit from the camera. Height is left to the
  // pilot (it hovers, comes down onto a cube and lifts), because single-camera depth is too noisy to aim with.
  const TABLE_MAP = { x: 0.24, z0: 0.27, z: 0.2, maxX: 0.42, minZ: 0.12, maxZ: 0.45, hover: 0.87 };
  function tableTarget(image, hand, size) {
    if (!shouldersSeen(image) || !hand) return null;
    const px = (p) => ({ x: p.x * size.w, y: p.y * size.h });
    const sL = px(image[11]), sR = px(image[12]), sw = Math.hypot(sL.x - sR.x, sL.y - sR.y);
    if (sw < 10) return null;
    const mid = { x: (sL.x + sR.x) / 2, y: (sL.y + sR.y) / 2 }, palm = px(hand[9]);
    const u = (palm.x - mid.x) / sw, v = (mid.y - palm.y) / sw; // unmirrored image: image right = your left = robot +x
    const clampV = (a, lo, hi) => Math.min(hi, Math.max(lo, a));
    return { x: clampV(u * TABLE_MAP.x, -TABLE_MAP.maxX, TABLE_MAP.maxX), y: TABLE_MAP.hover, z: clampV(TABLE_MAP.z0 + v * TABLE_MAP.z, TABLE_MAP.minZ, TABLE_MAP.maxZ) };
  }

  // ---- the pilot: your tracked hand -> what each robot hand does, one call per sim step ----
  // Grab assist: a webcam operator cannot hit the 1.6 cm / 8 mm grasp window, so near a cube the hand is guided onto
  // it and closes by itself, the held cube is lifted clear before it moves sideways, and near its own bin it is guided
  // over the bin and let go. The operator only has to bring the hand roughly there.
  // keep / keepBin: once chosen, a cube or bin stays chosen until you are clearly elsewhere (no flicker between two);
  // switchBy: another cube takes over when it is this much nearer; dwell: s your hand must stay slow near a cube before the
  // robot goes down, so a cube you only pass over is not taken (slow: m your hand may be ahead of its own 0.25 s average).
  // nudged: a cube that slid this far while the hand came down is being pushed, not picked.
  const ASSIST = { pick: 0.1, keep: 0.14, switchBy: 0.015, dwell: 0.25, slow: 0.05, nudged: 0.05, average: 0.25, place: 0.12, keepBin: 0.16, hover: 0.07, centred: 0.008, closeY: 0.005, releaseXZ: 0.015 }; // m
  // Two cubes about equally near: the robot waits longer (up to `wait` s) before it goes down, so you can see its marker
  // and steer. Depth counts half when choosing, since one camera gets it wrong by ~10 cm. Together they halve wrong picks.
  const UNSURE = { wait: 0.8, margin: 0.08, depth: 0.5 };
  const HOLD_LOST = 1; // s an arm keeps its place when tracking drops out; one that holds a cube waits for you
  const PACE = { free: { v: 0.45, a: 2.5 }, held: { v: 0.35, a: 1.8 } }; // commanded hand motion (m/s, m/s^2), gentler with a cube in the fingers
  // The command also never asks a joint for more than this share of its top speed: when joints saturate one by one the
  // hand swings off its line, even down through the table with a cube under it.
  const JOINT_SHARE = 0.9;
  const xzDist = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

  // Move `m` = { pos, vel } toward goal at no more than pace.v, speeding up and braking at pace.a.
  function glide(side, m, goal, pace, dt) {
    const d = sub(goal, m.pos), n = len(d), speed = Math.min(pace.v, Math.sqrt(2 * pace.a * n), n / dt), k = n > 1e-9 ? speed / n : 0;
    const dv = sub({ x: d.x * k, y: d.y * k, z: d.z * k }, m.vel), c = Math.min(1, (pace.a * dt) / Math.max(len(dv), 1e-9));
    m.vel = { x: m.vel.x + dv.x * c, y: m.vel.y + dv.y * c, z: m.vel.z + dv.z * c };
    const ahead = (f) => ({ x: m.pos.x + m.vel.x * dt * f, y: m.pos.y + m.vel.y * dt * f, z: m.pos.z + m.vel.z * dt * f });
    const from = R().ik(side, m.pos).q, turn = Math.max(...R().ik(side, ahead(1)).q.map((q, i) => Math.abs(q - from[i])));
    const f = Math.min(1, (JOINT_SHARE * R().MAX_JOINT_VEL * dt) / Math.max(turn, 1e-9));
    m.pos = ahead(f);
    m.vel = { x: m.vel.x * f, y: m.vel.y * f, z: m.vel.z * f };
  }

  function createPilot() {
    const arms = Object.fromEntries(['left', 'right'].map((side) => [side, { user: null, steady: null, seenAt: -Infinity, move: null, lock: null, since: 0, over: false, grip: 0, up: null }]));
    let table = null, driver = null, tableAt = -Infinity;
    const steadyTable = createSmoother(SMOOTH.point);

    // One tracked frame. raw: this hand's target, or null when it was not seen. Table mode: call it for the driving hand only.
    function track(mode, side, raw, t) {
      const A = arms[side];
      if (mode === 'table') {
        if (!raw) return; // the last point is kept for HOLD_LOST
        table = steadyTable(raw, t);
        tableAt = t;
        driver = side;
      } else if (raw) {
        if (!A.user || !A.steady) A.steady = createSmoother(SMOOTH.point);
        A.user = A.steady(raw, t);
        A.seenAt = t;
      }
    }

    function chooseCube(A, user, world) {
      // a cube that is falling or still settling (e.g. just let go over its bin) is not grabbed again
      // the one it is going down for may move: the fingers brush it
      const still = (c) => c.resting || (A.committed && c.color === A.lock);
      const free = world.cubes.filter((c) => !c.heldBy && still(c) && c.pos.y > W().TABLE.top && !W().cubeInBin(world, c) && user.y < c.pos.y + 0.2);
      const aim = (c) => Math.hypot(user.x - c.pos.x, UNSURE.depth * (user.z - c.pos.z));
      const [near, next] = free.map((c) => ({ c, d: aim(c) })).sort((a, b) => a.d - b.d), mine = free.find((c) => c.color === A.lock);
      A.unsure = next && next.d < ASSIST.keep ? Math.max(0, 1 - (next.d - near.d) / UNSURE.margin) : 0;
      if (mine && aim(mine) < ASSIST.keep && aim(mine) - near.d < ASSIST.switchBy) return mine;
      return near && near.d < ASSIST.pick ? near.c : null;
    }

    // Where the hand should go and whether it grips. stage (for the operator): move, over, down, grip, lift, carry, bin.
    function assisted(A, side, user, ee, closed, world) {
      const top = W().TABLE.top, held = world.cubes.find((c) => c.heldBy === side), carryY = top + W().BIN.height + W().CUBE + 0.03; // cube bottom clears the bin walls
      if (held) {
        if (!A.up) A.up = { x: ee.x, z: ee.z };
        if (!A.clear && ee.y < carryY - 0.02) return { target: { ...A.up, y: carryY }, grip: 1, stage: 'lift', cube: held.color };
        A.clear = true;
        const bin = W().binFor(world, held.color);
        A.over = xzDist(user, bin) < (A.over ? ASSIST.keepBin : ASSIST.place);
        const target = A.over ? { x: bin.x, y: carryY, z: bin.z } : { x: user.x, y: Math.max(user.y, carryY), z: user.z };
        return { target, grip: A.over && xzDist(ee, bin) < ASSIST.releaseXZ && ee.y < carryY + 0.03 ? 0 : 1, stage: A.over ? 'bin' : 'carry', cube: held.color };
      }
      [A.up, A.clear, A.over] = [null, false, false];
      const k = Math.min(1, 1 / (ASSIST.average * W().SIM_HZ)), m = A.mean || user;
      A.mean = { x: m.x + k * (user.x - m.x), z: m.z + k * (user.z - m.z) };
      const passing = xzDist(user, A.mean) > ASSIST.slow && ee.y > W().TABLE.top + W().CUBE / 2 + ASSIST.hover / 2; // once on the way down it finishes
      // one cube at a time: two held cubes whose bins are on opposite sides leave the arms blocking each other
      const busy = world.cubes.some((c) => R().ARMS.includes(c.heldBy)) || (side === 'right' && arms.left.committed);
      const cube = busy ? null : chooseCube(A, user, world), hoverY = (cube ? cube.pos.y : top + W().CUBE / 2) + ASSIST.hover;
      if (passing || (cube ? cube.color : null) !== A.lock) [A.lock, A.since] = [cube ? cube.color : null, world.t];
      if (!cube) return { target: { ...user, y: Math.max(user.y, hoverY) }, grip: 0, stage: 'move', cube: null }; // high enough not to shove cubes
      if (passing) return { target: { ...user, y: Math.max(user.y, hoverY) }, grip: 0, stage: 'over', cube: cube.color };
      if (!A.committed) A.from = { x: cube.pos.x, z: cube.pos.z };
      if (xzDist(cube.pos, A.from) > ASSIST.nudged) A.retry = true; // the hand is pushing it along: lift and come down on it again
      if (closed.missed) A.retry = true; // the fingers met with nothing in them: open, go back up, try again
      if (A.retry && ee.y > hoverY - 0.01 && closed.amount < 0.5) A.retry = false;
      const centred = xzDist(ee, cube.pos) < ASSIST.centred * (ee.y < hoverY - 0.02 ? 1.5 : 1);
      const down = !A.retry && centred && world.t - A.since > ASSIST.dwell + UNSURE.wait * A.unsure;
      const grip = down && Math.abs(ee.y - cube.pos.y) < ASSIST.closeY ? 1 : R().openGrip(cube.pos, world.cubes.map((c) => c.pos));
      return { target: { x: cube.pos.x, y: down ? cube.pos.y : hoverY, z: cube.pos.z }, grip, stage: grip === 1 ? 'grip' : down ? 'down' : 'over', cube: cube.color, unsure: A.unsure > 0.3 };
    }

    // No assist: you aim. In table mode your hand has no height, so a pinch lowers the robot hand, closes it, and lifts.
    function manual(A, side, user, ee, pinch, closed, world, mode) {
      const held = world.cubes.find((c) => c.heldBy === side), low = W().TABLE.top + W().CUBE / 2;
      if (mode !== 'table') return { target: user, grip: pinch ? 1 : 0, stage: held ? 'carry' : 'move', cube: held ? held.color : null };
      if (!pinch) [A.up, A.shut] = [null, false];
      else if (!A.up) A.up = { x: user.x, z: user.z };
      if (pinch && ee.y < low + ASSIST.closeY) A.shut = true;
      const lowered = pinch && !(A.shut && closed.amount > 0.95), lifting = A.up && ee.y < user.y - 0.02;
      return { target: { ...user, ...(lowered || lifting ? A.up : {}), y: lowered ? low : user.y }, grip: A.shut ? 1 : 0, stage: held ? 'carry' : pinch ? 'down' : 'move', cube: held ? held.color : null };
    }

    // One sim step: sets both arms on the policy. pinched: { left, right }, used only with assist off.
    // Returns { active, left, right }: each arm's { target, grip, stage, cube }, for the page to show.
    function command(ep, policy, { mode, assist, pinched = {} }) {
      const world = ep.world, dt = 1 / W().SIM_HZ, holder = world.cubes.find((c) => R().ARMS.includes(c.heldBy));
      const active = mode === 'table' ? (holder ? holder.heldBy : table && world.t - tableAt < HOLD_LOST && driver) : null, wish = {}, out = { active };
      for (const side of R().ARMS) {
        const A = arms[side], holds = world.cubes.some((c) => c.heldBy === side);
        if (mode !== 'table' && holds && !A.user) A.user = R().fk(side, ep.robot.q[side]).ee; // changed mode with a cube in hand: hold it here
        if (mode === 'table') wish[side] = side === active && table ? table : restTarget(side);
        else wish[side] = A.user && (holds || world.t - A.seenAt < HOLD_LOST) ? A.user : (A.user = null, restTarget(side));
      }
      if (mode !== 'table') [wish.left, wish.right] = separate(wish.left, wish.right);
      for (const side of R().ARMS) {
        const A = arms[side], ee = R().fk(side, ep.robot.q[side]).ee, amount = ep.robot.grip[side], holds = world.cubes.some((c) => c.heldBy === side);
        const closed = { amount, missed: A.grip === 1 && amount > 0.9 && !holds }, driven = mode === 'table' ? side === active : A.user;
        const o = !driven ? { target: wish[side], grip: 0, stage: 'rest', cube: null } : assist ? assisted(A, side, wish[side], ee, closed, world) : manual(A, side, wish[side], ee, pinched[side], closed, world, mode);
        if (!A.move) A.move = { pos: ee, vel: { x: 0, y: 0, z: 0 } };
        glide(side, A.move, o.target, holds ? PACE.held : PACE.free, dt);
        A.grip = o.grip;
        A.committed = o.stage === 'down' || o.stage === 'grip'; // set here, so an arm that is no longer driven lets go of its claim
        policy.set(side, A.move.pos, o.grip);
        out[side] = o;
      }
      return out;
    }

    return { track, command };
  }

  // Whole-arm pose hint for the 7-joint G1 render: your upper-arm and forearm directions in the robot frame.
  function armHint(world, side) {
    const g = armGeometry(world, side);
    if (!g) return null;
    return { upper: toRobotDelta(sub(g.elbow, g.shoulder)), fore: toRobotDelta(sub(g.wrist, g.elbow)) };
  }

  // Your hand from its 21 world landmarks (already turned like the body): where the fingers point and the palm faces, square
  // to each other, in the robot frame; and how far each finger is bent (radians, knuckle to tip; the thumb: 0 = out, 1 = across).
  const FINGERS = { index: 5, middle: 9, ring: 13, pinky: 17 };
  function handPose(lm, side) {
    const to = (a, b) => toRobotDelta(sub(lm[b], lm[a])), dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
    const turn = (a, b) => Math.acos(Math.min(1, Math.max(-1, dot(unit(a), unit(b))))), s = side === 'left' ? -1 : 1;
    const finger = unit(to(0, 9)), a = to(0, 5), b = to(0, 17);
    const n = { x: s * (a.y * b.z - a.z * b.y), y: s * (a.z * b.x - a.x * b.z), z: s * (a.x * b.y - a.y * b.x) }, along = dot(n, finger);
    const palm = unit({ x: n.x - along * finger.x, y: n.y - along * finger.y, z: n.z - along * finger.z });
    const curl = Object.fromEntries(Object.entries(FINGERS).map(([name, k]) => [name, turn(to(0, k), to(k, k + 1)) + turn(to(k, k + 1), to(k + 1, k + 3))]));
    // the thumb tip next to the index knuckle = out, at the pinky knuckle = across the palm
    const wide = len(to(17, 5)) || 1, reach = dot(to(5, 4), unit(to(5, 17)));
    return { finger, palm, curl: { ...curl, thumb: Math.min(1, Math.max(0, reach / wide)) } };
  }

  // "Copy my arms": createMimic() -> track(raw pose, image, hands, size, t), one tracked frame -> for each side
  // { source: 'arm' | 'hand' | null, target, hint: { upper, fore, finger, palm, curl }, hand: its image landmarks }.
  // The full pose arm leads when the elbow is inside the picture (the robot copies both segments), else the hand detector
  // (works when the camera sees only head, shoulders and hands), else nothing. hands = { landmarks, worldLandmarks }.
  function createMimic() {
    const body = createBody(), steady = { left: {}, right: {} }, last = {};
    const settle = (side, part, v, t) => (steady[side][part] = steady[side][part] || createSmoother(SMOOTH[part] || SMOOTH.direction))(v, t);
    const mimic = { world: null, calib: defaultCalib(), track };
    function track(raw, image, hands, size, t) {
      const world = (mimic.world = raw ? body(raw, image, size) : null), out = {}, byHand = assignHands(world && image, hands.landmarks);
      for (const side of R().ARMS) {
        const hand = byHand[side], seen = !!world && armVisible(image, side);
        const lm = hand && hands.worldLandmarks && hands.worldLandmarks[hands.landmarks.indexOf(hand)];
        if (seen) mimic.calib = refineLength(mimic.calib, world, side);
        if (seen && lm) last[side] = { t, pose: handPose(lm.map(body.turn), side) };
        const pose = seen && last[side] && t - last[side].t < HAND_HOLD ? last[side].pose : null; // a blink of the hand detector does not flick the wrist
        const hint = seen ? armHint(world, side) : null;
        if (hint) for (const k of ['upper', 'fore']) hint[k] = settle(side, k, unit(hint[k]), t);
        if (pose) for (const k of ['finger', 'palm', 'curl']) hint[k] = settle(side, k, pose[k], t);
        if (pose) hint.share = settle(side, 'share', { at: wristRoom(world, side, hint) }, t).at;
        const target = seen ? retargetArm(world, mimic.calib, side, pose && hint, pose ? hint.share : 0) : hand ? handTarget(image, hand, side, size, mimic.calib) : null;
        out[side] = { source: seen ? 'arm' : target ? 'hand' : null, target, hint, hand };
      }
      return out;
    }
    return mimic;
  }

  // The hints as drawn: only an arm that is moving freely copies your wrist and fingers. One that is over a cube, or holds
  // it, keeps the grasp posture (just the two arm directions), which is what fits the fingers around the cube.
  function freeHands(hints, doing) {
    return Object.fromEntries(R().ARMS.map((side) => {
      const h = hints[side];
      return [side, h && doing && doing[side].stage !== 'move' ? { upper: h.upper, fore: h.fore } : h];
    }));
  }

  // createSmoother(kind) -> (next, t seconds) -> smoothed copy of next, a flat object of numbers.
  function createSmoother({ still, fast, speed }) {
    let last = null;
    const weight = (hz, dt) => 1 / (1 + 1 / (2 * Math.PI * hz * dt));
    return (next, t) => {
      const keys = Object.keys(next), dt = last ? t - last.t : Infinity;
      if (dt <= 0) return last.at;
      if (dt > HOLD_LOST) last = { t, at: next, vel: Object.fromEntries(keys.map((k) => [k, 0])) };
      else {
        const v = weight(speed, dt), vel = Object.fromEntries(keys.map((k) => [k, last.vel[k] + v * ((next[k] - last.at[k]) / dt - last.vel[k])]));
        const a = weight(still + fast * Math.hypot(...keys.map((k) => vel[k])), dt);
        last = { t, vel, at: Object.fromEntries(keys.map((k) => [k, last.at[k] + a * (next[k] - last.at[k])])) };
      }
      return last.at;
    };
  }

  // Grip from a pinch value (thumb-index gap / hand size) with hysteresis; null pinch keeps the last state.
  function gripFrom(pinch, closed) {
    if (pinch == null) return closed;
    if (!closed && pinch < GRIP.closeAt) return true;
    if (closed && pinch > GRIP.openAt) return false;
    return closed;
  }

  // Teleop "policy": same interface as the mock GR00T policy, but every chunk row is the operator's
  // latest target (no prediction). The page clears the runner's queue each step so lag is one sim step.
  function createTeleopPolicy() {
    const targets = { left: { pos: { ...READY.left }, grip: 0 }, right: { pos: { ...READY.right }, grip: 0 } };
    const q = {};
    function set(side, pos, grip) {
      if (pos) targets[side].pos = pos;
      if (grip != null) targets[side].grip = grip;
    }
    function getAction() {
      const t0 = (globalThis.performance || Date).now();
      for (const side of R().ARMS) q[side] = R().ik(side, targets[side].pos).q;
      const row = R().toAction43(q, { left: targets.left.grip, right: targets.right.grip });
      const action = Array.from({ length: CR.groot.ACTION_HORIZON }, () => row.slice());
      return { action, meta: { plan: [], task: null, phase: 'teleop', trace: [action], latencyMs: (globalThis.performance || Date).now() - t0 } };
    }
    return { getAction, get_action: getAction, set, targets, modelCard: { name: 'human-arm teleoperation', learned: false } };
  }

  CR.teleop = { createBody, createMimic, freeHands, handPose, createSmoother, SMOOTH, POSE, READY, REACH, ROBOT_ARM, HAND_GAP, separate, calibrate, defaultCalib, refineLength, retargetArm, armHint, armVisible, restTarget, assignHands, handTarget, createPilot, ASSIST, tableTarget, TABLE_MAP, clampTarget, gripFrom, createTeleopPolicy, armGeometry };
  if (typeof module !== 'undefined') module.exports = CR;
})();
