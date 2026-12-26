// Desk arm simulation: servos that take time to move, the weight they carry, and cubes and bins to sort.
// It only ever READS the commanded angles. What is sent to the real arm never passes through here.
// createSim(arm) runs any arm that has the parts KIT lists below; the metal arm brings its own (core/desk-arm-metal.js).
//
// Cubes run in the unmodified core/physics.js, which only knows 50 mm cubes. The kit's desk has 20 mm ones, so the scene
// is handed over 2.5x bigger and time runs sqrt(2.5)x faster: with the same gravity that is exactly the same motion
// (Froude scaling), and its 80 g cube becomes 5.1 g here, the same wood.
// Everything named mm is this desk; cube.pos, bins and statics are in the scaled world, table top at W.TABLE.top.
//
// ESTIMATES, not measured on the kit: masses, friction, servo stiffness and every claw size (core/desk-arm-linkage.js).
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined') {
    require('./desk-arm.js');
    require('./desk-arm-linkage.js');
    require('./desk-arm-metal.js');
    require('./world.js'); // loads the cube physics; browser pages load all of these by <script>
  }
  const W = CR.world, D = CR.deskArm, { CLAW } = CR.deskArmLinkage, { add, sub, scale, cross } = CR.physics.math;
  const { arm: ARM, link_us: LINK } = D.CONFIG;
  const JOINT = Object.fromEntries(D.CONFIG.joints.map((j) => [j.name, j])), NAMES = Object.keys(JOINT);
  const RAD = Math.PI / 180, G = W.GRAVITY;

  const STEP_S = 1 / 120, SUBSTEPS = 4;
  // Simulated servos are led by a setpoint that eases in and out: top speed reached in EASE_S, the last degrees closed over LAND_S.
  const EASE_S = 0.25, LAND_S = 0.08;
  const cubeGrams = (cubeMm) => (1000 * CR.physics.MASS) / (W.CUBE / (cubeMm / 1000)) ** 3;
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  // ======== the acrylic kit ========
  const KIT_CUBE_MM = 20; // 30 mm cubes would need each finger opened 28 degrees, and then they squirt out of the claw

  const STALL_NM = 0.177, DEAD_BAND_US = 5; // MG90S data sheet at 4.8 V (the supply is 5 V)
  // Fitted to one lightly loaded SG90 at 5 V, as nobody published an MG90S (its sheet says 600 deg/s with no load).
  const TOP_SPEED = 500, STIFFNESS = 100; // deg/s; rad/s, critically damped
  const RAMP_US = 10, PULSE_S = 0.02; // the arm's own firmware moves its pulses at most this far per pulse: 45 deg/s
  const FULL_EFFORT_US = 100; // a servo held this far from its target pushes as hard as it can
  // Grams that ride on each part. Claw = its plates, fingers, screws and the 13.4 g servo.
  const MASS = { upper: 12, elbow: 8, fore: 10, claw: 29 };
  const FRICTION = 0.35; // acrylic on painted wood
  const WRIST_MIN_MM = 10; // same table clearance as the mapper

  // From the reach table (test: "reach"): at cube height the claw only reaches a ring 202-211 mm from the base axis,
  // over the bins about 171-224 mm. So the cubes lie on that ring and only the base has to be aimed.
  // Bins ahead and out to both sides, cubes in the two gaps between them, two in one gap and one in the other.
  // The gaps leave room for the open claw beside a bin or another cube.
  const RING_MM = 206, GAP_DEG = [18, 56], CUBE_APART_DEG = 13;
  const BIN_RING_MM = 195, BINS_DEG = [-75, 0, 75];

  const interp = (x, a, b, c, d) => c + ((x - a) * (d - c)) / (b - a);
  const usPerDeg = (j) => (j.us_max - j.us_min) / (j.max_deg - j.min_deg);

  // ---- where the arm is ----
  const wrist = (q) => ({ out: ARM.upper_mm * Math.sin(q.shoulder * RAD) + ARM.fore_mm * Math.sin(q.elbow * RAD),
    up: ARM.pivot_mm - ARM.upper_mm * Math.cos(q.shoulder * RAD) - ARM.fore_mm * Math.cos(q.elbow * RAD) });
  // Where the claw's frame sits (the wrist) and which way it points: ahead, to the operator's right, up. The rods keep it level.
  function frame(q) {
    const { out, up } = wrist(q), s = Math.sin(q.base * RAD), c = Math.cos(q.base * RAD);
    return { at: [-s * out, up, c * out], ahead: [-s, 0, c], right: [-c, 0, -s], up: [0, 1, 0] };
  }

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
  function weightLoad(q, heldGrams = 0) {
    const tip = MASS.claw + heldGrams;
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
  function clawPoints(gripper) {
    const tilt = gripper * CLAW.swing, s = Math.sin(tilt * RAD), c = Math.cos(tilt * RAD), under = CLAW.y - CLAW.padWidth / 2;
    const right = FINGER.map((p) => [...finger(tilt, p, s, c), under]), left = right.map(([x, off, y]) => [x, -off, y]);
    return [...right, ...left, ...PALM];
  }

  // Shoulder, elbow and grip point in mm on the desk, for the names in the 3D view.
  function marks(q) {
    const s = Math.sin(q.base * RAD), c = Math.cos(q.base * RAD), out = ARM.upper_mm * Math.sin(q.shoulder * RAD);
    return [[0, ARM.pivot_mm, 0], [-s * out, ARM.pivot_mm - ARM.upper_mm * Math.cos(q.shoulder * RAD), c * out], CR.deskArmPhysics.gripPoint(q)];
  }

  const KIT = {
    joints: D.CONFIG.joints, HOME: D.HOME, frame, legal, poseAt, weightLoad, friction: FRICTION, stiffness: STIFFNESS,
    servo: Object.fromEntries(NAMES.map((n) => [n, { stall: STALL_NM, speed: TOP_SPEED }])),
    dead: (n) => DEAD_BAND_US / usPerDeg(JOINT[n]), effort: (n) => FULL_EFFORT_US / usPerDeg(JOINT[n]), pace: (n) => RAMP_US / PULSE_S / usPerDeg(JOINT[n]),
    lifts: { shoulder: 1, elbow: 1 }, // which way is up: a servo is slower lifting than lowering
    claw: { gripX: CLAW.gripX, y: CLAW.y, points: clawPoints, contactAt, tilt: (gripper) => gripper * CLAW.swing, tipAt: (gripper) => toe(gripper * CLAW.swing)[0],
      palm: CLAW.gearX + CLAW.pitch, slab: KIT_CUBE_MM / 2 - 2, lever: () => Math.hypot(CLAW.padFrom, CLAW.padInner), mid: 40, size: 50, droop: 10 }, // every claw point is within `size` of `mid`, at any opening
    desk: { cube: KIT_CUBE_MM, lift: 0, table: [350, 275, 60], plate: [45, 73.5, -31.5], ring: RING_MM, spread: 3, gaps: GAP_DEG, apart: CUBE_APART_DEG, binRing: BIN_RING_MM, bins: BINS_DEG,
      pick: 55, keep: 70, cancel: 95, bin: 55, binKeep: 80, still: 15, depth: 1, below: Infinity, hover: 32, carry: 45, drop: 63, open: 50, openDrop: 60, direct: false },
  };

  // ======== any arm ========
  function createSim(arm) {
    const { frame, legal, poseAt, weightLoad, claw, desk: SET } = arm;
    const JOINT = Object.fromEntries(arm.joints.map((j) => [j.name, j])), NAMES = Object.keys(JOINT);
    const CUBE_MM = SET.cube, SCALE = W.CUBE / (CUBE_MM / 1000), K = SCALE / 1000; // mm -> scaled metres
    const DT = STEP_S * Math.sqrt(SCALE); // one step in the scaled world's time
    const BIN_MM = (W.BIN.inner + W.BIN.wall) / K, RIM_MM = W.BIN.height / K; // half outer width, height
    const GRAMS = cubeGrams(CUBE_MM);
    const world = ([x, y, z]) => [x * K, W.TABLE.top + y * K, z * K];
    const heightOf = (cube) => (cube.pos.y - W.TABLE.top) / K;
    const place = (f, [ahead, right, above]) => [0, 1, 2].map((i) => f.at[i] + ahead * f.ahead[i] + right * f.right[i] + above * f.up[i]);
    const gripPoint = (q) => place(frame(q), [claw.gripX, 0, claw.y]);
    const clawPoints = (q) => { const f = frame(q); return claw.points(q.gripper).map((p) => world(place(f, p))); };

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
    function jam(desk, q) {
      let worst = 0;
      const [x, y, z] = world(place(frame(q), [claw.mid, 0, 0])); // most of the time nothing is near: skip the exact test
      const near = (o, size) => Math.hypot(o.x - x, o.z - z) < (claw.size + size) * K;
      const cubes = loose(desk).filter((c) => near(c.pos, CUBE_MM) && Math.abs(c.pos.y - y) < 2 * CUBE_MM * K);
      const bins = desk.world.bins.filter((b) => near(b, BIN_MM * Math.SQRT2) && y < W.TABLE.top + W.BIN.height + claw.droop * K);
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
    const goal = (command, n) => clamp(command[n], JOINT[n].min_deg, JOINT[n].max_deg);
    // Move each servo's setpoint towards the command: limited speed and acceleration, so no step is ever chased flat out.
    function lead(desk, command, h) {
      const holding = !!desk.held, need = (n) => Math.abs(goal(command, n) - desk.servo[n].ramp) / arm.pace(n, holding);
      // joints that travel together arrive together: the others slow down to the one with the longest way to go
      const longest = arm.together ? Math.max(1e-9, ...NAMES.filter((n) => n !== 'gripper' && !desk.servo[n].blocked).map(need)) : 0;
      for (const n of NAMES) {
        const m = desk.servo[n], to = goal(command, n);
        if (m.still && Math.abs(to - desk.q[n]) <= arm.dead(n)) { m.rate = 0; continue; } // jitter inside the dead band
        const most = arm.pace(n, holding), gain = most / EASE_S, share = longest && n !== 'gripper' ? Math.min(1, need(n) / longest) : 1;
        const d = to - m.ramp, far = Math.abs(d), knee = gain * LAND_S * LAND_S;
        const want = Math.sign(d) * Math.min(most * share, far < knee ? far / LAND_S : Math.sqrt(2 * gain * (far - knee / 2)));
        m.rate += clamp(want - m.rate, -gain * h, gain * h);
        m.ramp += m.rate * h;
        const lag = arm.effort(n), held = clamp(m.ramp, desk.q[n] - lag, desk.q[n] + lag); // a stopped servo stores up no travel
        if (held !== m.ramp) Object.assign(m, { ramp: held, rate: 0 });
      }
    }

    function moveServos(desk, command) {
      const h = STEP_S / SUBSTEPS, load = weightLoad(desk.q, desk.held ? GRAMS : 0);
      for (let s = 0; s < SUBSTEPS; s++) {
        lead(desk, command, h);
        const next = { ...desk.q };
        for (const n of NAMES) {
          const j = JOINT[n], m = desk.servo[n], off = m.ramp - desk.q[n];
          if (m.still && Math.abs(goal(command, n) - desk.q[n]) <= arm.dead(n)) continue;
          // lifting is slower than lowering; never much faster than the setpoint, so a freed joint does not snap after it
          const top = Math.min(arm.servo[n].speed * (arm.lifts[n] && m.speed > 0 ? 1 - Math.min(1, load[n]) : 1), 1.25 * arm.pace(n, !!desk.held));
          m.speed = clamp(m.speed + (arm.stiffness * arm.stiffness * off - 2 * arm.stiffness * m.speed) * h, -top, top);
          next[n] = clamp(desk.q[n] + m.speed * h, j.min_deg, j.max_deg);
          m.still = Math.abs(off) < arm.dead(n) / 10 && Math.abs(m.speed) < 2;
          if (m.still) m.speed = 0;
        }
        advance(desk, next);
      }
      desk.load = Object.fromEntries(NAMES.map((n) => {
        const m = desk.servo[n], effort = Math.min(1, Math.abs(m.ramp - desk.q[n]) / arm.effort(n));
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
    // Turn of the cube against the jaws, -45..45 deg, or null if it is not standing on a face or the jaws are not level.
    const jawYaw = ({ right }) => (Math.abs(right[1]) < 0.3 ? Math.atan2(-right[2], -right[0]) / RAD : null);
    function skew(cube, yaw) {
      const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((v) => turn(cube.rot, v));
      if (yaw === null || !axes.some((v) => Math.abs(v[1]) > 0.95)) return null;
      const v = axes.find((a) => Math.abs(a[1]) < 0.7), deg = Math.atan2(-v[2], v[0]) / RAD + yaw;
      return deg - 90 * Math.round(deg / 90);
    }
    const halfWidth = (deg) => (CUBE_MM / 2) * (Math.cos(deg * RAD) + Math.abs(Math.sin(deg * RAD)));
    const STEEP = Math.SQRT1_2; // a claw pointing further down than this has the cube's height, not its depth, between palm and tips
    // Cube centre as the claw sees it, mm: ahead of the wrist, to the right, above the fingers.
    function seen(f, cube) {
      const d = [cube.pos.x / K - f.at[0], heightOf(cube) - f.at[1], cube.pos.z / K - f.at[2]], on = (a) => d[0] * a[0] + d[1] * a[1] + d[2] * a[2];
      return { ahead: on(f.ahead), right: on(f.right), above: on(f.up) - claw.y };
    }
    // The claw's turn as a quaternion. Unturned it looks along +z with its right at -x.
    function clawTurn({ ahead: z, right, up: y }) {
      const x = right.map((v) => -v), t = x[0] + y[1] + z[2];
      if (t > -0.5) { const w = Math.sqrt(1 + t) / 2, k = 1 / (4 * w); return { w, x: (y[2] - z[1]) * k, y: (z[0] - x[2]) * k, z: (x[1] - y[0]) * k }; }
      const k = [x[0], y[1], z[2]].indexOf(Math.max(x[0], y[1], z[2])), m = [x, y, z], [a, b] = [(k + 1) % 3, (k + 2) % 3];
      const r = Math.sqrt(1 + m[k][k] - m[a][a] - m[b][b]) / 2, v = [0, 0, 0];
      v[k] = r;
      v[a] = (m[k][a] + m[a][k]) / (4 * r);
      v[b] = (m[k][b] + m[b][k]) / (4 * r);
      return { w: (m[a][b] - m[b][a]) / (4 * r), x: v[0], y: v[1], z: v[2] };
    }
    function holdAngle(desk) {
      const { cube, ahead } = desk.held, half = halfWidth(skew(cube, jawYaw(frame(desk.q))) ?? 0);
      return claw.contactAt(half, ahead - half);
    }

    function tryGrab(desk) {
      const { q } = desk, f = frame(q), yaw = jawYaw(f);
      if (!JOINT.gripper) return;
      for (const cube of desk.world.cubes) {
        const p = seen(f, cube), turned = skew(cube, yaw);
        if (turned === null || Math.abs(p.right) > 3 || Math.abs(p.above) > claw.slab) continue;
        const half = halfWidth(turned), rear = p.ahead - (f.ahead[1] < -STEEP ? CUBE_MM / 2 : half);
        if (rear < claw.palm || rear > claw.tipAt(q.gripper) - 6) continue; // against the palm, or on the fingertips only
        if (q.gripper > claw.contactAt(half, rear) + 0.5) continue;
        desk.held = { cube, ahead: p.ahead, above: p.above, rot: times(back(clawTurn(f)), times(spin(-turned), cube.rot)), target: at(cube) };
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
      const { q, held } = desk, f = frame(q), stop = holdAngle(desk), tilt = claw.tilt(stop) * RAD;
      // only an opening claw lets go: a closing one is still catching up with a cube that is turning square
      if (q.gripper > stop + 1 && desk.servo.gripper.ramp > q.gripper) return letGo(desk);
      // The closing jaws square the cube up; the spring alone is too soft to turn it against the table's friction.
      const crooked = clamp(skew(held.cube, jawYaw(f)) ?? 0, -SQUARE_DEG, SQUARE_DEG);
      held.cube.rot = times(spin(-crooked), held.cube.rot);
      const target = world(place(f, [held.ahead, 0, claw.y + held.above])), missing = sub(target, at(held.cube));
      if (Math.hypot(...missing) > CR.grasp.SLIP_DIST) return letGo(desk);
      const push = (desk.load.gripper * arm.servo.gripper.stall) / ((2 * claw.lever(stop)) / 1000); // N on each pad
      const spare = Math.sqrt(Math.max(0, arm.friction ** 2 - Math.tan(tilt) ** 2)); // tilted pads use up friction to stop it squirting out
      const most = (2 * push * spare) / (GRAMS / 1000); // m/s2, the same in both scales
      const [x, y, z] = held.target;
      held.cube.grip = { target: { x, y, z }, vel: scale(sub(target, held.target), 1 / DT), rot: times(clawTurn(f), held.rot),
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
        mm(0, -10, SET.table[2], SET.table[0], 10, SET.table[1]),
        ...(SET.plate ? [mm(0, 1.4, SET.plate[2], SET.plate[0], 1.4, SET.plate[1])] : []), // the arm's base plate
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
      const bins = SET.bins.map((deg, i) => { const [x, , z] = spot(deg, SET.binRing); return { color: binColors[i], x, z }; });
      const [from, to] = SET.gaps, pair = r.next() < 0.5 ? 1 : -1, first = r.range(from, to - SET.apart);
      const angles = [pair * first, pair * r.range(first + SET.apart, to), -pair * r.range(from, to)];
      const cubes = shuffled(W.COLORS, r).map((color, i) => {
        const deg = angles[i], [x, y, z] = spot(deg, SET.ring + r.range(-SET.spread, SET.spread), CUBE_MM / 2);
        return { color, pos: { x, y, z }, rot: spin(-deg + r.range(-15, 15)), vel: [0, 0, 0], spin: [0, 0, 0], heldBy: null, resting: true };
      });
      return { cubes, bins, statics: statics(bins) };
    }

    // A new desk; the arm keeps its pose `q` if you give one.
    function createDesk(seed, q = arm.HOME) {
      return { world: layout(seed), held: null, aim: null, q: { ...q }, load: weightLoad(q),
        servo: Object.fromEntries(NAMES.map((n) => [n, { ramp: q[n], rate: 0, speed: 0, still: true, blocked: false }])) };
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
    // Steers the SIMULATED claw only. Rest your hand near a cube and it lines up, comes down, closes and lifts; near that
    // cube's bin it lets go. It remembers what it is doing in desk.aim, so call it once per step.
    const DWELL_S = 0.25, SMOOTH_S = 0.2, STRAY_S = 0.3; // rest before it takes a cube; steadying of your hand; how long "moved away" takes
    const polar = (x, z) => ({ base: Math.atan2(-x, z) / RAD, radius: Math.hypot(x, z) });
    const inAnyBin = (desk, c) => desk.world.bins.some((b) => Math.abs(c.pos.x - b.x) < BIN_MM * K && Math.abs(c.pos.z - b.z) < BIN_MM * K);
    const over = (cube, height, slack) => { const p = polar(cube.pos.x / K, cube.pos.z / K); return poseAt(p.base, p.radius, height, slack); };
    const canPick = (desk, cube) => !inAnyBin(desk, cube) && skew(cube, 0) !== null && !!over(cube, heightOf(cube) + SET.lift, 8);

    function assist(desk, command) {
      if (!JOINT.gripper) return command;
      const [ux, uy, uz] = gripPoint(command), [x, y, z] = gripPoint(desk.q), user = polar(ux, uz);
      const aim = (desk.aim ??= { hand: [ux, uz], cube: null, next: null, waited: 0, away: 0 });
      aim.hand = [ux, uz].map((v, i) => aim.hand[i] + (v - aim.hand[i]) * (STEP_S / SMOOTH_S));
      const [hx, hz] = aim.hand, r = Math.hypot(hx, hz) || 1, out = [hx / r, hz / r];
      const miss = (ox, oz) => { const dx = ox - hx, dz = oz - hz; return Math.hypot(dx * out[1] - dz * out[0], SET.depth * (dx * out[0] + dz * out[1])); };
      const reach = (c) => miss(c.pos.x / K, c.pos.z / K);
      const lifted = (height) => ({ ...(poseAt(user.base, user.radius, Math.max(uy, height), 40) ?? command), gripper: command.gripper });
      if (desk.held) {
        const { cube } = desk.held, bin = W.binFor(desk.world, cube.color), bx = bin.x / K, bz = bin.z / K, p = polar(bx, bz);
        // straight up first, so the cube is not dragged along the table; only a clear move away ends that early
        aim.spot ??= polar(cube.pos.x / K, cube.pos.z / K);
        const up = !aim.clear && y < SET.carry - 8 && reach(cube) < SET.cancel && poseAt(aim.spot.base, aim.spot.radius, SET.carry, 12);
        if (up) return { ...up, gripper: 0 };
        aim.clear = true;
        aim.bin = miss(bx, bz) < (aim.bin ? SET.binKeep : SET.bin);
        if (!aim.bin) return { ...(SET.direct && uy >= SET.carry ? command : lifted(SET.carry)), gripper: 0 };
        const off = Math.hypot(x - bx, z - bz), there = off < 5 && y > SET.drop - 18;
        return { ...(poseAt(p.base, p.radius, off > 20 ? SET.carry : SET.drop, 5) ?? command), gripper: there ? SET.openDrop : 0 };
      }
      Object.assign(aim, { spot: null, clear: false, bin: false });
      let cube = aim.cube && canPick(desk, aim.cube) ? aim.cube : null;
      if (cube) {
        aim.away = reach(cube) > (aim.down ? SET.cancel : SET.keep) || uy >= SET.below ? aim.away + STEP_S : 0;
        if (aim.away > STRAY_S) cube = null;
      }
      if (!cube || !aim.down) {
        const best = uy < SET.below ? desk.world.cubes.filter((c) => reach(c) < SET.pick && canPick(desk, c)).sort((a, b) => reach(a) - reach(b))[0] : undefined;
        if (cube && best && best !== cube && reach(best) + SET.pick / 5 < reach(cube)) cube = null; // clearly another one
        if (!cube) {
          // a hand that is only passing over is well ahead of its own average
          const resting = best && best === aim.next && Math.hypot(ux - hx, uz - hz) < SET.still;
          Object.assign(aim, { next: best, waited: resting ? aim.waited + STEP_S : 0, down: false, retry: false, away: 0 });
          if (aim.waited >= DWELL_S) cube = best;
        }
      }
      aim.cube = cube;
      if (!cube) return SET.direct ? command : lifted(SET.hover); // a copied arm must stay a copy until you are at a cube
      const p = seen(frame(desk.q), cube), height = heightOf(cube) + SET.lift, low = y < height + 12;
      // closed on nothing: go up, open and try again
      if (desk.q.gripper < 5) aim.retry = true;
      else if (desk.q.gripper > SET.open - 5) aim.retry = false;
      const lined = !aim.retry && Math.abs(p.right) < (low ? 6 : 2) && Math.abs(Math.hypot(x, z) - polar(cube.pos.x / K, cube.pos.z / K).radius) < 11 && (low || desk.q.gripper > SET.open - 5);
      if (!lined) return { ...(over(cube, height + SET.hover - CUBE_MM / 2, 12) ?? command), gripper: SET.open };
      aim.down = true;
      return { ...over(cube, height, 8), gripper: y < height + 3 ? 0 : SET.open };
    }

    const sorted = (desk) => desk.world.cubes.filter((c) => W.cubeInBin(desk.world, c)).length;
    // Cubes nobody can pick any more: knocked off the ring, fallen over an edge, or in the wrong bin.
    const lost = (desk) => desk.world.cubes.filter((c) => c.resting && !c.heldBy && !W.cubeInBin(desk.world, c) && !canPick(desk, c)).length;
    // Cube or bin position in metres on the drawn desk (table top = 0).
    const toMetres = ({ x, y = W.TABLE.top, z }) => [x / SCALE, (y - W.TABLE.top) / SCALE, z / SCALE];

    return { STEP_S, CUBE_MM, SCALE, RIM_MM, createDesk, step, assist, sorted, lost, legal, gripPoint, poseAt, weightLoad: (q, holding) => weightLoad(q, holding ? GRAMS : 0), contactAt: claw.contactAt, toMetres };
  }

  CR.deskArmPhysics = { ...createSim(KIT), wrist, marks, createSim };
  if (typeof module !== 'undefined') module.exports = CR;
})();
