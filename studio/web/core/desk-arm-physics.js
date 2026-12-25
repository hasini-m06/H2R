// Desk arm simulation: four servos that take time to move, the weight they carry, and cubes and bins to sort.
// It only ever READS the commanded angles. What is sent to the real arm never passes through here.
//
// Cubes run in the unmodified core/physics.js, which only knows 50 mm cubes. This desk has 20 mm ones, so the scene is
// handed over 2.5x bigger and time runs sqrt(2.5)x faster: with the same gravity that is exactly the same motion
// (Froude scaling), and its 80 g cube becomes 5.1 g here, the same wood.
// Everything named mm is this desk; cube.pos, bins and statics are in the scaled world, table top at W.TABLE.top.
//
// ESTIMATES, not measured on the kit: masses, friction, servo stiffness and every claw size (core/desk-arm-linkage.js).
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined') {
    require('./desk-arm.js');
    require('./desk-arm-linkage.js');
    require('./world.js'); // loads the cube physics; browser pages load all of these by <script>
  }
  const W = CR.world, D = CR.deskArm, { CLAW } = CR.deskArmLinkage, { add, sub, scale, cross } = CR.physics.math;
  const { arm: ARM, link_us: LINK } = D.CONFIG;
  const JOINT = Object.fromEntries(D.CONFIG.joints.map((j) => [j.name, j])), NAMES = Object.keys(JOINT);
  const RAD = Math.PI / 180, G = W.GRAVITY;

  const STEP_S = 1 / 120, SUBSTEPS = 4;
  const CUBE_MM = 20; // 30 mm cubes would need each finger opened 28 degrees, and then they squirt out of the claw
  const SCALE = W.CUBE / (CUBE_MM / 1000), K = SCALE / 1000; // mm -> scaled metres
  const DT = STEP_S * Math.sqrt(SCALE); // one step in the scaled world's time

  const STALL_NM = 0.177, DEAD_BAND_US = 5; // MG90S data sheet at 4.8 V (the supply is 5 V)
  // Fitted to one lightly loaded SG90 at 5 V, as nobody published an MG90S (its sheet says 600 deg/s with no load).
  const TOP_SPEED = 500, STIFFNESS = 100; // deg/s; rad/s, critically damped
  const PULSE_S = 0.02, RAMP_US = 10; // the arm's own firmware moves its pulses at most this far per pulse: 45 deg/s
  const FULL_EFFORT_US = 100; // a servo held this far from its target pushes as hard as it can
  // Grams that ride on each part. Claw = its plates, fingers, screws and the 13.4 g servo.
  const MASS = { upper: 12, elbow: 8, fore: 10, claw: 29, cube: (1000 * CR.physics.MASS) / SCALE ** 3 };
  const FRICTION = 0.35; // acrylic on painted wood
  const WRIST_MIN_MM = 10; // same table clearance as the mapper

  // From the reach table (test: "reach"): at cube height the claw only reaches a ring 202-211 mm from the base axis,
  // over the bins about 171-224 mm. So the cubes lie on that ring and only the base has to be aimed.
  // Bins ahead and out to both sides, cubes in the two gaps between them, two in one gap and one in the other.
  // The gaps leave room for the open claw beside a bin or another cube.
  const RING_MM = 206, GAP_DEG = [18, 56], CUBE_APART_DEG = 13;
  const BIN_RING_MM = 195, BINS_DEG = [-75, 0, 75];
  const BIN_MM = (W.BIN.inner + W.BIN.wall) / K, RIM_MM = W.BIN.height / K; // half outer width, height

  const interp = (x, a, b, c, d) => c + ((x - a) * (d - c)) / (b - a);
  const usPerDeg = (j) => (j.us_max - j.us_min) / (j.max_deg - j.min_deg);
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const world = ([x, y, z]) => [x * K, W.TABLE.top + y * K, z * K];
  const heightOf = (cube) => (cube.pos.y - W.TABLE.top) / K;

  // ---- where the arm is ----
  const wrist = (q) => ({ out: ARM.upper_mm * Math.sin(q.shoulder * RAD) + ARM.fore_mm * Math.sin(q.elbow * RAD),
    up: ARM.pivot_mm - ARM.upper_mm * Math.cos(q.shoulder * RAD) - ARM.fore_mm * Math.cos(q.elbow * RAD) });
  // A point of the claw: ahead of the wrist, to the operator's right, above the wrist -> [x, y, z] mm on the desk.
  function placer(q) {
    const { out, up } = wrist(q), s = Math.sin(q.base * RAD), c = Math.cos(q.base * RAD);
    return ([ahead, right, above]) => [-s * (out + ahead) - c * right, up + above, c * (out + ahead) - s * right];
  }
  const place = (q, point) => placer(q)(point);
  const gripPoint = (q) => place(q, [CLAW.gripX, 0, CLAW.y]);

  // Rods free, claw off the table and joints in range. Everything the simulation shows passes this, also between poses.
  function legal(q) {
    const us = (n) => interp(q[n], JOINT[n].min_deg, JOINT[n].max_deg, JOINT[n].us_min, JOINT[n].us_max);
    const rods = us('shoulder') + LINK.sign * us('elbow');
    return NAMES.every((n) => q[n] >= JOINT[n].min_deg - 1e-6 && q[n] <= JOINT[n].max_deg + 1e-6)
      && rods >= LINK.min - 1 && rods <= LINK.max + 1 && wrist(q).up >= WRIST_MIN_MM - 1e-6;
  }

  // Joint angles that put the grip point `radius` out and `height` up (mm), or null. With `slack`, the nearest radius that works.
  function poseAt(base, radius, height, slack = 0) {
    const up = height - CLAW.y - ARM.pivot_mm, { upper_mm: a, fore_mm: b } = ARM;
    for (let i = 0; i <= 2 * slack; i++) {
      const out = radius - CLAW.gripX + (i % 2 ? -1 : 1) * Math.ceil(i / 2), d = Math.hypot(out, up);
      if (d >= a + b) continue;
      const line = Math.atan2(out, -up), bend = (k, m) => Math.acos((k * k + d * d - m * m) / (2 * k * d));
      const q = { base, shoulder: (line + bend(a, b)) / RAD, elbow: (line - bend(b, a)) / RAD, gripper: 0 };
      if (legal(q)) return q;
    }
    return null;
  }

  // Share of stall torque the arm's own weight asks for. Parallel rods, so each servo only feels the height it changes:
  // the forearm servo sits on the base, and the level rods, not a servo, carry the claw's overhang.
  function weightLoad(q, holding) {
    const tip = MASS.claw + (holding ? MASS.cube : 0);
    const load = (grams, mm, deg) => (G * grams * mm * 1e-6 * Math.sin(deg * RAD)) / STALL_NM;
    return { base: 0, gripper: 0, elbow: load(MASS.fore / 2 + tip, ARM.fore_mm, q.elbow),
      shoulder: load(MASS.upper / 2 + MASS.elbow + MASS.fore + tip, ARM.upper_mm, q.shoulder) };
  }

  // ---- the claw ----
  function finger(tilt, [x, out], s = Math.sin(tilt * RAD), c = Math.cos(tilt * RAD)) {
    return [CLAW.gearX + x * c - out * s, CLAW.pitch + x * s + out * c]; // [ahead of the wrist, off the centre line]
  }
  const heel = (tilt) => finger(tilt, [CLAW.padFrom, CLAW.padInner]), toe = (tilt) => finger(tilt, [CLAW.padTo, CLAW.padInner]);
  // Gripper angle at which both pads touch something `half` wide each side whose near face is at `rear`.
  function contactAt(half, rear) {
    let lo = JOINT.gripper.min_deg, hi = JOINT.gripper.max_deg;
    for (let i = 0; i < 20; i++) {
      const mid = (lo + hi) / 2, tilt = mid * CLAW.swing, [x, off] = heel(tilt);
      if (off + Math.max(0, rear - x) * Math.tan(tilt * RAD) > half) hi = mid;
      else lo = mid;
    }
    return hi;
  }
  // Points along the outline, close enough together that no cube slips between them.
  const outline = (path) => path.flatMap((p, i) => {
    const next = path[(i + 1) % path.length], n = Math.ceil(Math.hypot(next[0] - p[0], next[1] - p[1]) / 5);
    return Array.from({ length: n }, (_, k) => [p[0] + ((next[0] - p[0]) * k) / n, p[1] + ((next[1] - p[1]) * k) / n]);
  });
  const FINGER = outline(CLAW.finger), PALM = outline([[6, -18], [34, -18], [34, 24], [6, 24]]).map(([x, r]) => [x, r, -1.4]);
  function clawPoints(q) {
    const tilt = q.gripper * CLAW.swing, s = Math.sin(tilt * RAD), c = Math.cos(tilt * RAD), under = CLAW.y - CLAW.padWidth / 2;
    const put = placer(q), right = FINGER.map((p) => [...finger(tilt, p, s, c), under]), left = right.map(([x, off, y]) => [x, -off, y]);
    return [...right, ...left, ...PALM].map((p) => world(put(p)));
  }

  // ---- contact between claw and scene ----
  function turn(q, v) {
    const u = [q.x, q.y, q.z], t = scale(cross(u, v), 2);
    return add(add(v, scale(t, q.w)), cross(u, t));
  }
  const back = (q) => ({ x: -q.x, y: -q.y, z: -q.z, w: q.w });
  const spin = (deg) => ({ x: 0, y: Math.sin((deg * RAD) / 2), z: 0, w: Math.cos((deg * RAD) / 2) });
  const times = (a, b) => ({ w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w });
  const at = (c) => [c.pos.x, c.pos.y, c.pos.z];

  // How deep point p is in a cube, and the outward normal of the face it is nearest to.
  function insideCube(p, cube) {
    const half = W.CUBE / 2, d = sub(p, at(cube));
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 3 * half * half) return null;
    const l = turn(back(cube.rot), d), gaps = l.map((v) => half - Math.abs(v)), pen = Math.min(...gaps);
    if (pen <= 0) return null;
    const k = gaps.indexOf(pen);
    return { pen, n: turn(cube.rot, [0, 1, 2].map((i) => (i === k ? Math.sign(l[i]) || 1 : 0))) };
  }

  const loose = (desk) => desk.world.cubes.filter((c) => c !== desk.held?.cube);
  // How far the claw is pressed into something that stops it: a bin (solid to an open claw), or a cube.
  // A cube may be pushed aside, so only its top, or a side that will not give way, counts.
  const GIVE = 3 * K, TOUCH = 0.3 * K;
  const CLAW_MID_MM = 40, CLAW_SIZE_MM = 50; // every claw point is within this circle, at any opening
  function jam(desk, q) {
    let worst = 0;
    const [x, y, z] = world(place(q, [CLAW_MID_MM, 0, 0])); // most of the time nothing is near: skip the exact test
    const near = (o, size) => Math.hypot(o.x - x, o.z - z) < (CLAW_SIZE_MM + size) * K;
    const cubes = loose(desk).filter((c) => near(c.pos, CUBE_MM) && Math.abs(c.pos.y - y) < 2 * CUBE_MM * K);
    const bins = desk.world.bins.filter((b) => near(b, BIN_MM * Math.SQRT2) && y < W.TABLE.top + W.BIN.height + 10 * K);
    if (!cubes.length && !bins.length) return 0;
    for (const p of clawPoints(q)) {
      for (const b of bins) {
        const pen = Math.min(BIN_MM * K - Math.abs(p[0] - b.x), BIN_MM * K - Math.abs(p[2] - b.z), W.TABLE.top + W.BIN.height - p[1]);
        worst = Math.max(worst, pen - TOUCH);
      }
      for (const c of cubes) {
        const hit = insideCube(p, c);
        if (hit) worst = Math.max(worst, hit.pen - (hit.n[1] > 0.7 ? TOUCH : GIVE));
      }
    }
    return worst;
  }

  // Claw points that are inside a loose cube shove it out of the way (unit mass: it cancels). Friction with the
  // table and other cubes is the solver's job right after.
  function shove(desk, before, after) {
    const inertia = 6 / W.CUBE ** 2; // inverse, of a unit mass cube
    for (const cube of loose(desk)) {
      after.forEach((p, i) => {
        const hit = insideCube(p, cube);
        if (!hit || hit.n[1] > 0.7) return;
        const away = scale(hit.n, -1), r = sub(p, at(cube)), arm = cross(r, away);
        const speed = (v) => v[0] * away[0] + v[1] * away[1] + v[2] * away[2];
        const want = speed(scale(sub(p, before[i]), 1 / DT)) + Math.min(0.25, (0.5 * hit.pen) / DT);
        const j = (want - speed(add(cube.vel, cross(cube.spin, r)))) / (1 + inertia * (arm[0] ** 2 + arm[1] ** 2 + arm[2] ** 2));
        cube.resting = false;
        cube.calm = 0;
        if (j <= 0) return;
        cube.vel = add(cube.vel, scale(away, j));
        cube.spin = add(cube.spin, scale(arm, j * inertia));
      });
    }
  }

  // ---- servos ----
  function moveServos(desk, command) {
    const h = STEP_S / SUBSTEPS, load = weightLoad(desk.q, desk.held);
    for (let s = 0; s < SUBSTEPS; s++) {
      desk.sincePulse += h;
      const pulse = desk.sincePulse >= PULSE_S;
      if (pulse) desk.sincePulse -= PULSE_S;
      const next = { ...desk.q };
      for (const n of NAMES) {
        const j = JOINT[n], m = desk.servo[n], perDeg = usPerDeg(j), most = RAMP_US / perDeg;
        if (pulse) m.ramp += clamp(clamp(command[n], j.min_deg, j.max_deg) - m.ramp, -most, most);
        const off = m.ramp - desk.q[n];
        if (m.still && Math.abs(off) * perDeg <= DEAD_BAND_US) continue;
        const top = TOP_SPEED * (m.speed > 0 ? 1 - Math.min(1, load[n]) : 1); // lifting is slower than lowering
        m.speed = clamp(m.speed + (STIFFNESS * STIFFNESS * off - 2 * STIFFNESS * m.speed) * h, -top, top);
        next[n] = clamp(desk.q[n] + m.speed * h, j.min_deg, j.max_deg);
        m.still = Math.abs(off) * perDeg < 0.5 && Math.abs(m.speed) < 2;
        if (m.still) m.speed = 0;
      }
      advance(desk, next);
    }
    desk.load = Object.fromEntries(NAMES.map((n) => {
      const m = desk.servo[n], effort = Math.min(1, (Math.abs(m.ramp - desk.q[n]) * usPerDeg(JOINT[n])) / FULL_EFFORT_US);
      return [n, m.blocked ? Math.max(effort, load[n]) : load[n]];
    }));
  }

  // Go to `next`, but a joint that would break a rod, reach the table or press into something stops where it is.
  function advance(desk, next) {
    for (const n of NAMES) desk.servo[n].blocked = false;
    if (desk.held) {
      const stop = holdAngle(desk);
      if (next.gripper < stop) {
        next.gripper = Math.min(stop, Math.max(desk.q.gripper, next.gripper));
        Object.assign(desk.servo.gripper, { speed: 0, blocked: true });
      }
    }
    const limit = jam(desk, desk.q) + 1e-9, ok = (q) => legal(q) && jam(desk, q) <= limit;
    if (ok(next)) return void (desk.q = next);
    for (const n of NAMES) {
      if (next[n] === desk.q[n]) continue;
      const q = { ...desk.q, [n]: next[n] };
      if (ok(q)) desk.q = q;
      else Object.assign(desk.servo[n], { speed: 0, blocked: true });
    }
  }

  // ---- holding a cube ----
  // Turn of the cube against the claw, -45..45 deg, or null if it is not standing on a face.
  function skew(cube, base) {
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((v) => turn(cube.rot, v));
    if (!axes.some((v) => Math.abs(v[1]) > 0.95)) return null;
    const v = axes.find((a) => Math.abs(a[1]) < 0.7), deg = Math.atan2(-v[2], v[0]) / RAD + base;
    return deg - 90 * Math.round(deg / 90);
  }
  const halfWidth = (deg) => (CUBE_MM / 2) * (Math.cos(deg * RAD) + Math.abs(Math.sin(deg * RAD)));
  // Cube centre as the claw sees it, mm: ahead of the wrist, to the right, above the fingers.
  function seen(q, cube) {
    const x = cube.pos.x / K, z = cube.pos.z / K, s = Math.sin(q.base * RAD), c = Math.cos(q.base * RAD), { out, up } = wrist(q);
    return { ahead: -s * x + c * z - out, right: -c * x - s * z, above: heightOf(cube) - up - CLAW.y };
  }
  function holdAngle(desk) {
    const { cube, ahead } = desk.held, half = halfWidth(skew(cube, desk.q.base) ?? 0);
    return contactAt(half, ahead - half);
  }

  function tryGrab(desk) {
    const { q } = desk, tilt = q.gripper * CLAW.swing;
    for (const cube of desk.world.cubes) {
      const p = seen(q, cube), turned = skew(cube, q.base);
      if (turned === null || Math.abs(p.right) > 3 || Math.abs(p.above) > CUBE_MM / 2 - 2) continue;
      const half = halfWidth(turned), rear = p.ahead - half;
      if (rear < CLAW.gearX + CLAW.pitch || rear > toe(tilt)[0] - 6) continue; // against the palm, or on the fingertips only
      if (q.gripper > contactAt(half, rear) + 0.5) continue;
      desk.held = { cube, ahead: p.ahead, above: p.above, rot: times(spin(q.base - turned), cube.rot), target: at(cube) };
      Object.assign(cube, { heldBy: 'desk', resting: false });
      return;
    }
  }

  const SQUARE_DEG = 1; // most the jaws turn a cube per step
  function letGo(desk) {
    CR.grasp.letGo(desk.held.cube);
    desk.held = null;
  }

  // The physics holds the cube with a spring no stronger than friction allows; past that it slips out.
  function carry(desk) {
    const { q, held } = desk, stop = holdAngle(desk), tilt = (stop * CLAW.swing) * RAD;
    if (q.gripper > stop + 1) return letGo(desk);
    // The closing jaws square the cube up; the spring alone is too soft to turn it against the table's friction.
    const crooked = clamp(skew(held.cube, q.base) ?? 0, -SQUARE_DEG, SQUARE_DEG);
    held.cube.rot = times(spin(-crooked), held.cube.rot);
    const target = world(place(q, [held.ahead, 0, CLAW.y + held.above])), missing = sub(target, at(held.cube));
    if (Math.hypot(...missing) > CR.grasp.SLIP_DIST) return letGo(desk);
    const lever = Math.hypot(CLAW.padFrom, CLAW.padInner) / 1000, push = (desk.load.gripper * STALL_NM) / (2 * lever); // N on each pad
    const spare = Math.sqrt(Math.max(0, FRICTION ** 2 - Math.tan(tilt) ** 2)); // tilted pads use up friction to stop it squirting out
    const most = (2 * push * spare) / (MASS.cube / 1000); // m/s2, the same in both scales
    const [x, y, z] = held.target;
    held.cube.grip = { target: { x, y, z }, vel: scale(sub(target, held.target), 1 / DT), rot: times(spin(-q.base), held.rot),
      strength: most / ((CR.grasp.GRIP_MU * CR.grasp.GRIP_FORCE) / CR.physics.MASS) };
    held.target = target;
  }

  // ---- the desk ----
  // Box as core/physics.js wants its fixed parts, with points along the top edges so cubes land on thin rims.
  function solid(c, h) {
    const edges = [], step = CR.physics.EDGE_STEP, top = c[1] + h[1];
    for (const s of [-1, 1]) {
      for (let x = -h[0]; x <= h[0] + 1e-9; x += step) edges.push([c[0] + x, top, c[2] + s * h[2]]);
      for (let z = -h[2]; z <= h[2] + 1e-9; z += step) edges.push([c[0] + s * h[0], top, c[2] + z]);
    }
    return { c, h, edges };
  }
  function statics(bins) {
    const T = W.TABLE.top, B = W.BIN, outer = B.inner + B.wall, off = B.inner + B.wall / 2;
    const mm = (x, y, z, hx, hy, hz) => solid(world([x, y, z]), [hx * K, hy * K, hz * K]);
    return [
      { c: [0, -0.5, 0], h: [5, 0.5, 5], edges: [] }, // the floor
      mm(0, -10, 60, 350, 10, 275), mm(0, 1.4, -31.5, 45, 1.4, 73.5), // table, and the arm's base plate
      ...bins.flatMap(({ x, z }) => [
        solid([x, T + B.floor / 2, z], [outer, B.floor / 2, outer]),
        ...[-1, 1].flatMap((s) => [solid([x + s * off, T + B.height / 2, z], [B.wall / 2, B.height / 2, outer]),
          solid([x, T + B.height / 2, z + s * off], [outer, B.height / 2, B.wall / 2])]),
      ]),
    ];
  }

  function shuffled(list, r) {
    return list.map((v) => [r.next(), v]).sort((a, b) => a[0] - b[0]).map(([, v]) => v);
  }
  function layout(seed) {
    const r = W.rng(seed), binColors = shuffled(W.COLORS, r);
    const spot = (deg, mm, up = 0) => world([-Math.sin(deg * RAD) * mm, up, Math.cos(deg * RAD) * mm]);
    const bins = BINS_DEG.map((deg, i) => { const [x, , z] = spot(deg, BIN_RING_MM); return { color: binColors[i], x, z }; });
    const [from, to] = GAP_DEG, pair = r.next() < 0.5 ? 1 : -1, first = r.range(from, to - CUBE_APART_DEG);
    const angles = [pair * first, pair * r.range(first + CUBE_APART_DEG, to), -pair * r.range(from, to)];
    const cubes = shuffled(W.COLORS, r).map((color, i) => {
      const deg = angles[i], [x, y, z] = spot(deg, RING_MM + r.range(-3, 3), CUBE_MM / 2);
      return { color, pos: { x, y, z }, rot: spin(-deg + r.range(-15, 15)), vel: [0, 0, 0], spin: [0, 0, 0], heldBy: null, resting: true };
    });
    return { cubes, bins, statics: statics(bins) };
  }

  // A new desk; the arm keeps its pose `q` if you give one.
  function createDesk(seed, q = D.HOME) {
    return { world: layout(seed), held: null, q: { ...q }, load: weightLoad(q, false), sincePulse: 0,
      servo: Object.fromEntries(NAMES.map((n) => [n, { ramp: q[n], speed: 0, still: true, blocked: false }])) };
  }

  // Advance everything by STEP_S towards the commanded angles.
  function step(desk, command) {
    const before = clawPoints(desk.q);
    moveServos(desk, command);
    if (desk.held) carry(desk);
    else tryGrab(desk);
    shove(desk, before, clawPoints(desk.q));
    CR.physics.step(desk.world, DT);
  }

  // ---- grab assist ----
  // Steers the SIMULATED claw only. Near a cube it lines up, comes down, closes and lifts; near that cube's bin it lets go.
  const NEAR_MM = 40, HOVER_MM = 32, CARRY_MM = 45, DROP_MM = 63, OPEN_DEG = 50, OPEN_DROP_DEG = 60;
  const polar = (x, z) => ({ base: Math.atan2(-x, z) / RAD, radius: Math.hypot(x, z) });
  const inAnyBin = (desk, c) => desk.world.bins.some((b) => Math.abs(c.pos.x - b.x) < BIN_MM * K && Math.abs(c.pos.z - b.z) < BIN_MM * K);
  const over = (cube, height, slack) => { const p = polar(cube.pos.x / K, cube.pos.z / K); return poseAt(p.base, p.radius, height, slack); };
  const canPick = (desk, cube) => !inAnyBin(desk, cube) && skew(cube, 0) !== null && !!over(cube, heightOf(cube), 8);

  function assist(desk, command) {
    const [ux, uy, uz] = gripPoint(command), [x, y, z] = gripPoint(desk.q), user = polar(ux, uz);
    const lifted = (height) => ({ ...(poseAt(user.base, user.radius, Math.max(uy, height), 40) ?? command), gripper: command.gripper });
    if (desk.held) {
      const bin = W.binFor(desk.world, desk.held.cube.color), bx = bin.x / K, bz = bin.z / K, p = polar(bx, bz);
      if (Math.hypot(ux - bx, uz - bz) > NEAR_MM) return { ...lifted(CARRY_MM), gripper: 0 };
      const there = Math.hypot(x - bx, z - bz) < 5 && y > CARRY_MM;
      return { ...poseAt(p.base, p.radius, DROP_MM, 5), gripper: there ? OPEN_DROP_DEG : 0 };
    }
    const reach = (c) => Math.hypot(ux - c.pos.x / K, uz - c.pos.z / K);
    const cube = desk.world.cubes.filter((c) => reach(c) < NEAR_MM && canPick(desk, c)).sort((a, b) => reach(a) - reach(b))[0];
    if (!cube) return lifted(HOVER_MM);
    const p = seen(desk.q, cube), height = heightOf(cube), low = y < height + 12;
    const lined = Math.abs(p.right) < (low ? 6 : 2) && Math.abs(p.ahead - CLAW.gripX) < 11 && (low || desk.q.gripper > OPEN_DEG - 5);
    if (!lined) return { ...over(cube, height + HOVER_MM - CUBE_MM / 2, 12), gripper: OPEN_DEG };
    return { ...over(cube, height, 8), gripper: y < height + 3 ? 0 : OPEN_DEG };
  }

  const sorted = (desk) => desk.world.cubes.filter((c) => W.cubeInBin(desk.world, c)).length;
  // Cubes nobody can pick any more: knocked off the ring, fallen over an edge, or in the wrong bin.
  const lost = (desk) => desk.world.cubes.filter((c) => c.resting && !c.heldBy && !W.cubeInBin(desk.world, c) && !canPick(desk, c)).length;
  // Cube or bin position in metres on the drawn desk (table top = 0).
  const toMetres = ({ x, y = W.TABLE.top, z }) => [x / SCALE, (y - W.TABLE.top) / SCALE, z / SCALE];

  CR.deskArmPhysics = { STEP_S, CUBE_MM, SCALE, RIM_MM, createDesk, step, assist, sorted, lost, legal, wrist, gripPoint, poseAt, weightLoad, contactAt, toMetres };
  if (typeof module !== 'undefined') module.exports = CR;
})();
