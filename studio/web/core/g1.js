// Unitree G1 kinematics from the vendored URDF (CR.G1_MODEL): forward kinematics for every link,
// a damped-least-squares arm IK (7 joints, analytic Jacobian) and a speed-limited motion layer that put the 5-finger Inspire hand's grasp point on a world
// target (fingers forward-down, palm toward the cube), a fixed standing stance, and finger angles from a 0..1 grip.
// World frame: y up, robot faces +z, so URDF x (forward) -> world z, URDF y (robot's left) -> world x.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const BASE_Z = -0.02; // pelvis origin along the facing direction (m)
  // Stance: slight knee bend, as G1 stands in its own demos; hip + knee + ankle pitch sum to 0 so feet are flat.
  const STANCE = { hip_pitch: -0.25, knee: 0.5, ankle_pitch: -0.25 };
  // Inspire hand base frame: fingers along -y (knuckles at y = -0.137), palm surface on the -x side (thumb side).
  const HAND_LINK = { left: 'L_hand_base_link', right: 'R_hand_base_link' };
  // cube centre in the grasp, sitting toward the pinky side of the palm so the lowest finger clears the table
  // at the finger roots, so the fingers curl around the cube's far face (a power grasp, not a palm press)
  const GRASP_IN_PALM = { left: [-0.05, -0.145, -0.016], right: [-0.05, -0.145, 0.016] };
  // grip = 1 targets (rad) for the 6 actuated joints; distal joints follow through URDF mimic multipliers
  const HAND_CLOSE = { thumb_proximal_yaw: 1.1, thumb_proximal_pitch: 0.45, index_proximal: 1.0, middle_proximal: 1.0, ring_proximal: 1.0, pinky_proximal: 1.0 };
  const THUMB_OPEN_YAW = 0.6; // thumb rests partly opposed, like the Inspire hand's ready pose
  const ARM_JOINTS = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'];
  // Side grasp: fingers point forward along the table, tilted down only slightly, so the curled fingers
  // wrap the cube's side faces at its own height instead of stabbing down into the tabletop.
  const PALM_ROLL = 1.0; // downward share of the palm-normal goal (0 = palm vertical)
  const FINGER_TILT = 0.12; // downward component of the finger direction (rise over run)
  // G1 elbow: 0 = forearm at 90 deg to the upper arm, + straightens (~1.57 = straight), - flexes further
  const ELBOW_MAX = 1.35, ELBOW_REST = 0.2; // IK stops short of a locked-straight arm; rest = slightly open bend
  const MAX_STEP = 0.15, DAMPING = 4e-4, SOFT_DAMPING = 1e-3; // rad per iteration; DLS lambda^2 for hand / other goals
  // How the drawn arm moves (createArms): the pace of posture changes, and the URDF motor speeds that never are exceeded
  const MOTION = { vel: 5, acc: 60 }; // rad/s, rad/s^2; 5 rad/s is about a person's brisk elbow or wrist
  const URDF_SPEED = [37, 37, 37, 37, 37, 22, 22]; // rad/s, ARM_JOINTS order (the packed model drops <limit velocity>)

  // ---- 4x4 row-major matrices ----
  const mul = (a, b) => {
    const o = new Array(16);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
    return o;
  };
  function originMat([x, y, z], [r, p, w]) {
    const cr = Math.cos(r), sr = Math.sin(r), cp = Math.cos(p), sp = Math.sin(p), cw = Math.cos(w), sw = Math.sin(w);
    // URDF rpy: R = Rz(yaw) * Ry(pitch) * Rx(roll)
    return [cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr, x, sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr, y, -sp, cp * sr, cp * cr, z, 0, 0, 0, 1];
  }
  function axisMat([x, y, z], q) {
    const c = Math.cos(q), s = Math.sin(q), t = 1 - c;
    return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0, t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0, t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0, 0, 0, 0, 1];
  }
  const apply = (m, [x, y, z]) => [m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7], m[8] * x + m[9] * y + m[10] * z + m[11]];

  let cache = null;
  function model() {
    if (cache) return cache;
    const M = CR.G1_MODEL;
    if (!M) throw new Error('G1 model not loaded (assets/g1/g1-model.js)');
    const byName = {}, children = {};
    for (const j of M.urdf.joints) {
      byName[j.name] = j;
      (children[j.parent] = children[j.parent] || []).push(j);
      j.origin = originMat(j.xyz, j.rpy);
    }
    for (const l of Object.values(M.urdf.links)) if (l) l.origin = originMat(l.xyz, l.rpy);
    cache = { M, byName, children, pelvisY: 0 };
    cache.pelvisY = standHeight(cache);
    return cache;
  }

  function stanceQ() {
    const q = {};
    for (const side of ['left', 'right']) for (const [k, v] of Object.entries(STANCE)) q[`${side}_${k}_joint`] = v;
    return q;
  }

  // World transform of every link for joint angles q (missing joints = 0).
  function fk(q, pelvisY) {
    const m = model();
    const base = [0, 1, 0, 0, 0, 0, 1, pelvisY === undefined ? m.pelvisY : pelvisY, 1, 0, 0, BASE_Z, 0, 0, 0, 1];
    const out = { pelvis: base };
    const walk = (link) => {
      for (const j of m.children[link] || []) {
        let t = mul(out[link], j.origin);
        if (j.type !== 'fixed') t = mul(t, axisMat(j.axis, j.mimic ? (q[j.mimic] || 0) * j.mimicK : q[j.name] || 0));
        out[j.child] = t;
        walk(j.child);
      }
    };
    walk('pelvis');
    return out;
  }

  // Pelvis height that puts the lowest sole vertex on the floor (y = 0) in the stance pose.
  function standHeight(m) {
    const T = fk(stanceQ(), 0), mesh = m.M.meshes.left_ankle_roll_link, link = m.M.urdf.links.left_ankle_roll_link;
    const bytes = typeof Buffer !== 'undefined' ? Buffer.from(mesh.p, 'base64') : Uint8Array.from(atob(mesh.p), (ch) => ch.charCodeAt(0));
    const p = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2), L = mul(T.left_ankle_roll_link, link.origin);
    let min = Infinity;
    for (let i = 0; i < p.length; i += 3) min = Math.min(min, apply(L, [p[i] * m.M.unit, p[i + 1] * m.M.unit, p[i + 2] * m.M.unit])[1]);
    return -min;
  }

  const armNames = (side) => ARM_JOINTS.map((n) => `${side}_${n}_joint`);
  const graspPoint = (side, T) => apply(T[HAND_LINK[side]], GRASP_IN_PALM[side]);

  function shoulder(side) {
    const t = fk(stanceQ())[`${side}_shoulder_pitch_link`];
    return { x: t[3], y: t[7], z: t[11] };
  }

  // ---- arm chain: joint frames and world axes, enough for an analytic Jacobian ----
  // The torso is fixed, so only the 7 arm joints + palm need multiplying (same result as fk()).
  const armChains = {};
  function chain(side, q) {
    let c = armChains[side];
    if (!c) {
      const m = model(), joints = [...armNames(side), `${side === 'left' ? 'L' : 'R'}_base_link_joint`].map((n) => m.byName[n]);
      const lim = joints.slice(0, 7).map((j) => ({ lower: j.lower, upper: /elbow/.test(j.name) ? ELBOW_MAX : j.upper })); // never a locked-straight elbow
      c = armChains[side] = { torso: fk(stanceQ())[joints[0].parent], joints, lim };
    }
    let t = c.torso;
    const o = [], a = [];
    for (let j = 0; j < 7; j++) {
      t = mul(t, c.joints[j].origin);
      const [x, y, z] = c.joints[j].axis;
      o.push([t[3], t[7], t[11]]);
      a.push([t[0] * x + t[1] * y + t[2] * z, t[4] * x + t[5] * y + t[6] * z, t[8] * x + t[9] * y + t[10] * z]);
      t = mul(t, axisMat(c.joints[j].axis, q[j]));
    }
    const hand = mul(t, c.joints[7].origin);
    return { o, a, hand, lim: c.lim };
  }

  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm = (v) => { const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
  // Velocity of a point / direction carried by the first k joints, one column per joint.
  const pointJac = (C, p, k) => C.a.map((a, j) => (j < k ? cross(a, sub(p, C.o[j])) : [0, 0, 0]));
  const dirJac = (C, d) => C.a.map((a) => cross(a, d));

  // ---- keeping out of things ----
  // Boxes around the torso and head meshes and the table top, and spheres along the forearm and palm.
  const BODY = [[[-0.108, 0.81, -0.091], [0.108, 1.128, 0.06]], [[-0.078, 1.097, -0.086], [0.078, 1.303, 0.054]]];
  const MARGIN = 0.005, BLOCK = 10; // m kept free around each sphere; weight of that over the pose goals
  function armPoints(C) {
    const mid = C.o[3].map((v, i) => (v + C.o[6][i]) / 2);
    // [point, number of joints moving it, radius]
    return [[C.o[3], 3, 0.032], [mid, 4, 0.028], [C.o[6], 6, 0.025], [apply(C.hand, [-0.02, -0.08, 0]), 7, 0.022]];
  }
  // Signed gap between a sphere and a box (negative = overlapping), and the direction that opens it.
  function boxGap(p, r, [lo, hi]) {
    const near = p.map((v, k) => Math.min(hi[k], Math.max(lo[k], v))), d = sub(p, near), len = Math.hypot(...d);
    if (len > 0) return [len - r, d.map((v) => v / len)];
    let depth = Infinity, n;
    for (let k = 0; k < 3; k++) for (const [face, sign] of [[lo[k], -1], [hi[k], 1]]) if (Math.abs(p[k] - face) < depth) { depth = Math.abs(p[k] - face); n = [0, 0, 0]; n[k] = sign; }
    return [-depth - r, n];
  }
  function gaps(p, r, others) {
    const out = BODY.map((b) => boxGap(p, r, b));
    const T = CR.world && CR.world.TABLE;
    // the table only ever pushes up: a link under the top must come back over it, not leave through the bottom
    if (T && Math.abs(p[0]) < T.maxX && p[2] > T.minZ && p[2] < T.maxZ) out.push([p[1] - r - T.top, [0, 1, 0]]);
    for (const [q, , rq] of others) { const d = sub(p, q), len = Math.hypot(...d) || 1e-9; out.push([len - r - rq, d.map((v) => v / len)]); }
    return out;
  }
  const list = (side, q) => armNames(side).map((n) => q[n] || 0);
  // Smallest gap (m) between this arm and the torso, head, table and, if given, the other arm.
  function clearance(side, q, otherQ) {
    const others = otherQ ? armPoints(chain(side === 'left' ? 'right' : 'left', list(side === 'left' ? 'right' : 'left', otherQ))) : [];
    return Math.min(...armPoints(chain(side, list(side, q))).flatMap(([p, , r]) => gaps(p, r, others).map((g) => g[0])));
  }

  // ---- arm IK ----
  // Two priority levels of damped least squares. First: the grasp point on the target. Then, only in the joint
  // motions that leave the grasp point where it is: keep out of things, the operator's upper-arm and forearm
  // directions (or a relaxed elbow without them), fingers forward with the palm inward.
  function softRows(side, C, q, tgt, hint, others) {
    const s = side === 'left' ? 1 : -1, J = [], e = [];
    const row = (w, err, cols) => { for (let k = 0; k < 3; k++) { J.push(cols.map((c) => w * c[k])); e.push(w * err[k]); } };
    const h = C.hand, finger = [-h[1], -h[5], -h[9]], palm = [-h[0], -h[4], -h[8]];
    const ir = Math.hypot(1, PALM_ROLL), inward = [-s / ir, -PALM_ROLL / ir, 0]; // palm inboard and partly down, so the finger row lies flatter
    row(hint ? 0.04 : 0.1, sub(hint ? norm([hint.fore.x, hint.fore.y, hint.fore.z]) : fingerGoal(side, tgt), finger), dirJac(C, finger));
    row(hint ? 0.02 : 0.05, sub(inward, palm), dirJac(C, palm));
    if (hint) {
      const [, roll, , el, , , wr] = C.o, up = norm([hint.upper.x, hint.upper.y, hint.upper.z]), fore = norm([hint.fore.x, hint.fore.y, hint.fore.z]);
      const lu = Math.hypot(...sub(el, roll)), lf = Math.hypot(...sub(wr, el));
      const jr = pointJac(C, roll, 1), je = pointJac(C, el, 3), jw = pointJac(C, wr, 6);
      row(1, sub(up.map((v) => v * lu), sub(el, roll)), je.map((c, j) => sub(c, jr[j])));
      row(1, sub(fore.map((v) => v * lf), sub(wr, el)), jw.map((c, j) => sub(c, je[j])));
    }
    // posture: elbow slightly out and bent, wrist straight
    const rest = [0, 0.2 * s, 0, ELBOW_REST, 0, 0, 0];
    const w = hint ? [0.005, 0.005, 0.005, 0.005, 0.01, 0.03, 0.03] : [0, 0.05, 0.05, 0.05, 0.03, 0.03, 0.03];
    for (let j = 0; j < 7; j++) if (w[j]) { J.push(rest.map((_, k) => (k === j ? w[j] : 0))); e.push(w[j] * (rest[j] - q[j])); }
    const [Ja, ea] = avoidRows(C, others);
    return [J.concat(Ja), e.concat(ea)];
  }
  // One row per overlapping (or nearly overlapping) arm sphere, pushing it out.
  function avoidRows(C, others) {
    const J = [], e = [];
    for (const [p, k, r] of armPoints(C)) {
      for (const [gap, n] of gaps(p, r, others)) {
        if (gap >= MARGIN) continue;
        J.push(pointJac(C, p, k).map((c) => BLOCK * dot(n, c)));
        e.push(BLOCK * (MARGIN - gap));
      }
    }
    return [J, e];
  }

  // (J J^T + damping I)^-1 J, as the 7 x rows damped pseudo-inverse
  function pinv(J, damping) {
    const A = J.map((ra, i) => J.map((rb, k) => ra.reduce((s, v, j) => s + v * rb[j], i === k ? damping : 0)));
    const inv = J.map((_, c) => solveLinear(A, J.map((__, r) => (r === c ? 1 : 0))));
    return J[0].map((_, j) => J.map((__, c) => J.reduce((s, row, r) => s + row[j] * inv[c][r], 0)));
  }

  // One step from q (7 angles). Joints in `locked` sit on a limit and are left out.
  function ikStep(C, tgt, soft, locked) {
    const g = apply(C.hand, GRASP), free = (row) => row.map((v, j) => (locked[j] ? 0 : v));
    const jg = pointJac(C, g, 7), J1 = [0, 1, 2].map((k) => free(jg.map((c) => c[k]))), Jp = pinv(J1, soft ? DAMPING : 1e-6);
    const dq = matVec(Jp, sub(tgt, g));
    if (!soft) return dq;
    const N = dq.map((_, i) => dq.map((__, j) => (i === j ? 1 : 0) - J1.reduce((s, row, k) => s + Jp[i][k] * row[j], 0)));
    // least squares over the leftover motion: z minimises |B z - left|, B = soft rows x N (plain loops: hot path)
    const [J2, e2] = soft, H = dq.map((_, i) => dq.map((__, k) => (i === k ? SOFT_DAMPING : 0))), h = new Array(7).fill(0), B = new Array(7);
    for (let r = 0; r < J2.length; r++) {
      const row = free(J2[r]);
      let left = e2[r];
      for (let j = 0; j < 7; j++) left -= row[j] * dq[j];
      for (let j = 0; j < 7; j++) { let v = 0; for (let k = 0; k < 7; k++) v += row[k] * N[k][j]; B[j] = v; }
      for (let i = 0; i < 7; i++) { h[i] += B[i] * left; for (let k = 0; k < 7; k++) H[i][k] += B[i] * B[k]; }
    }
    const z = solveLinear(H, h);
    const nz = matVec(N, z);
    return dq.map((v, i) => v + nz[i]);
  }

  let GRASP = null; // GRASP_IN_PALM of the side being solved
  // Iterates q (7 angles, a new array is returned). soft = false: grasp point only, smallest joint change;
  // 'clear': the grasp point, then only keeping out of things.
  function iterate(side, tgt, q0, iters, hint, others, soft) {
    let q = q0.slice();
    GRASP = GRASP_IN_PALM[side];
    for (let it = 0; it < iters; it++) {
      const C = chain(side, q), rows = soft === 'clear' ? avoidRows(C, others) : soft ? softRows(side, C, q, tgt, hint, others) : null, locked = [];
      let dq = ikStep(C, tgt, rows, locked);
      const stuck = dq.map((v, j) => (q[j] <= C.lim[j].lower && v < 0) || (q[j] >= C.lim[j].upper && v > 0));
      if (stuck.some(Boolean)) dq = ikStep(C, tgt, rows, stuck);
      dq = clampStep(dq, MAX_STEP);
      q = q.map((v, j) => Math.min(C.lim[j].upper, Math.max(C.lim[j].lower, v + dq[j])));
      if (Math.max(...dq.map(Math.abs)) < 2e-4) break;
    }
    return q;
  }

  const reachError = (side, q, tgt) => Math.hypot(...sub(tgt, apply(chain(side, q).hand, GRASP_IN_PALM[side])));
  const neutral = (side) => [0, side === 'left' ? 0.2 : -0.2, 0, ELBOW_REST, 0, 0, 0];

  // Solves with the soft goals, then closes the last millimetres on the grasp point alone.
  function solve(side, tgt, q0, iters, hint, others) {
    let q = iterate(side, tgt, q0, iters, hint, others, true);
    if (reachError(side, q, tgt) > 1e-3) q = iterate(side, tgt, q, 6, hint, others, false);
    return q;
  }

  // Arm IK for one target {x, y, z}; returns { q: {joint: angle}, err (m) }.
  // hint (optional, teleop): { upper, fore } directions of the operator's upper arm and forearm in the world frame.
  function solveArm(side, target, qInit, iters = 40, tol = 2e-3, hint = null) {
    const names = armNames(side), tgt = [target.x, target.y, target.z];
    let best = solve(side, tgt, qInit ? list(side, qInit) : neutral(side), iters, hint, []), err = reachError(side, best, tgt);
    // a warm start can be caught against a joint limit: try from neutral and switch only if clearly better
    if (qInit && err > Math.max(tol, 0.02)) {
      const q = solve(side, tgt, neutral(side), 60, hint, []), e = reachError(side, q, tgt);
      if (e < err / 2) [best, err] = [q, e];
    }
    return { q: { ...stanceQ(), ...Object.fromEntries(names.map((n, j) => [n, best[j]])) }, err };
  }

  // The two arms as drawn, over time. step(ee: {left, right}, hints, dt seconds of sim time) -> { left: q, right: q }.
  // A goal pose is solved from the previous goal (same solution branch), followed under MOTION limits, and then
  // corrected so the grasp point is on the sim hand again: the hand is never late, only the elbow and wrist are.
  function createArms() {
    let state = null, out = null;
    function stepArm(side, target, hint, dt, others) {
      const tgt = [target.x, target.y, target.z], prev = state[side];
      let goal = solve(side, tgt, prev.goal, 8, hint, others);
      if (reachError(side, goal, tgt) > 0.02) {
        const q = solve(side, tgt, neutral(side), 40, hint, others);
        if (reachError(side, q, tgt) < reachError(side, goal, tgt) / 2) goal = q;
      }
      let q = prev.q.map((v, j) => {
        const gap = goal[j] - v, want = Math.sign(gap) * Math.min(MOTION.vel, Math.sqrt(2 * MOTION.acc * Math.abs(gap)), Math.abs(gap) / dt);
        return v + (prev.v[j] + Math.max(-MOTION.acc * dt, Math.min(MOTION.acc * dt, want - prev.v[j]))) * dt;
      });
      if (reachError(side, q, tgt) > 1e-3) q = iterate(side, tgt, q, 8, hint, others, false);
      // the way between two clear poses can cut a corner of the chest: step out of it at once (torso, head and
      // table only: the other arm moves every frame, and chasing it here makes the elbow jump)
      const C = chain(side, q);
      if (armPoints(C).some(([p, , r]) => gaps(p, r, []).some(([gap]) => gap < -MARGIN))) q = iterate(side, tgt, iterate(side, tgt, q, 3, hint, [], 'clear'), 4, hint, [], false);
      q = q.map((v, j) => prev.q[j] + Math.max(-URDF_SPEED[j] * dt, Math.min(URDF_SPEED[j] * dt, v - prev.q[j])));
      return { goal, q, v: q.map((v, j) => (v - prev.q[j]) / dt) };
    }
    function step(ee, hints, dt) {
      if (state && dt === 0) return out; // the sim is paused or has not advanced
      const jumped = !state || !(dt > 0) || dt > 0.5, next = {};
      for (const side of ['left', 'right']) {
        const hint = hints && hints[side], other = side === 'left' ? 'right' : 'left';
        const seen = next[other] || (state && state[other]), others = seen ? armPoints(chain(other, seen.q)) : [];
        if (jumped) {
          const q = list(side, solveArm(side, ee[side], null, 80, 2e-3, hint).q), clear = solve(side, [ee[side].x, ee[side].y, ee[side].z], q, 10, hint, others);
          next[side] = { goal: clear, q: clear, v: clear.map(() => 0) };
        } else next[side] = stepArm(side, ee[side], hint, dt, others);
      }
      state = next;
      out = Object.fromEntries(['left', 'right'].map((s) => [s, Object.fromEntries(armNames(s).map((n, j) => [n, state[s].q[j]]))]));
      return out;
    }
    return { step };
  }

  // Fingers point horizontally away from the shoulder (toward the target), tilted slightly down; straight ahead
  // when the hand is nearly under the shoulder, where "away from it" would spin.
  const SHOULDER_CACHE = {};
  function fingerGoal(side, tgt) {
    const s = SHOULDER_CACHE[side] || (SHOULDER_CACHE[side] = shoulder(side));
    const flat = norm([tgt[0] - s.x, 0, tgt[2] - s.z + 0.05]);
    return norm([flat[0], -FINGER_TILT, flat[2]]);
  }

  // small steps keep DLS on one solution branch
  const clampStep = (dq, max) => { const m = Math.max(...dq.map(Math.abs)); return m > max ? dq.map((v) => (v * max) / m) : dq; };
  const matVec = (M, v) => M.map((row) => row.reduce((s, a, k) => s + a * v[k], 0));

  function solveLinear(A, b) {
    const n = b.length, M = A.map((row, i) => [...row, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n);
    for (let r = n - 1; r >= 0; r--) {
      let v = M[r][n];
      for (let k = r + 1; k < n; k++) v -= M[r][k] * x[k];
      x[r] = v / M[r][r];
    }
    return x;
  }

  // Inspire finger angles for a 0..1 grip (actuated joints only; mimic joints follow in fk()).
  function handQ(side, grip) {
    const q = {}, P = side === 'left' ? 'L' : 'R';
    for (const [k, close] of Object.entries(HAND_CLOSE)) {
      const j = model().byName[`${P}_${k}_joint`], open = k === 'thumb_proximal_yaw' ? THUMB_OPEN_YAW : 0;
      q[j.name] = Math.min(j.upper, Math.max(j.lower, open + grip * (close - open)));
    }
    return q;
  }

  // Finger chains (links from palm outward); the last link's tip is extrapolated by its own joint offset.
  const FINGERS = { thumb: ['thumb_proximal_base', 'thumb_proximal', 'thumb_intermediate', 'thumb_distal'], index: ['index_proximal', 'index_intermediate'], middle: ['middle_proximal', 'middle_intermediate'], ring: ['ring_proximal', 'ring_intermediate'], pinky: ['pinky_proximal', 'pinky_intermediate'] };
  const FINGER_DRIVE = { thumb: ['thumb_proximal_yaw', 'thumb_proximal_pitch'], index: ['index_proximal'], middle: ['middle_proximal'], ring: ['ring_proximal'], pinky: ['pinky_proximal'] };
  const CONTACT_SKIN = 0.002; // fingertip pad thickness (m)

  function fingerPoints(P, chain, T) {
    const pts = chain.map((l) => apply(T[`${P}_${l}`], [0, 0, 0]));
    const last = model().byName[`${P}_${chain[chain.length - 1]}_joint`];
    pts.push(apply(T[`${P}_${chain[chain.length - 1]}`], last.xyz));
    return pts;
  }

  // Inspire finger angles that curl toward `grip` but stop where each finger meets the held cube
  // (cube: {pos, rot, half}); bisects all five fingers together, one FK per iteration.
  function graspHand(side, q, grip, cube) {
    const P = side === 'left' ? 'L' : 'R', open = handQ(side, 0), shut = handQ(side, grip);
    const lo = {}, hi = {}, h = cube.half + CONTACT_SKIN, r = cube.rot;
    for (const f of Object.keys(FINGERS)) [lo[f], hi[f]] = [0, 1];
    const blend = (s) => {
      const out = {};
      for (const [f, js] of Object.entries(FINGER_DRIVE)) for (const j of js) { const n = `${P}_${j}_joint`; out[n] = open[n] + s[f] * (shut[n] - open[n]); }
      return out;
    };
    const inCube = (p) => {
      const d = [p[0] - cube.pos.x, p[1] - cube.pos.y, p[2] - cube.pos.z], u = [-r.x, -r.y, -r.z];
      const t = cross(u, d).map((v) => 2 * v), l = d.map((v, k) => v + r.w * t[k] + cross(u, t)[k]);
      return l.every((v) => Math.abs(v) < h);
    };
    for (let it = 0; it < 7; it++) {
      const mid = {};
      for (const f of Object.keys(FINGERS)) mid[f] = (lo[f] + hi[f]) / 2;
      const T = fk({ ...q, ...blend(mid) });
      for (const [f, chain] of Object.entries(FINGERS)) {
        if (fingerPoints(P, chain, T).some(inCube)) hi[f] = mid[f]; else lo[f] = mid[f];
      }
    }
    return blend(lo);
  }

  CR.g1 = { MOTION, createArms, clearance, STANCE, GRASP_IN_PALM, model, stanceQ, fk, solveArm, handQ, graspHand, shoulder, graspPoint, armNames, apply };
  if (typeof module !== 'undefined') module.exports = CR;
})();
