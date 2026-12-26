// The metal desk arm (serial brackets, MG996R / MG995 servos): where its parts are, which poses it can take, and
// "copy my arm": your upper arm and forearm set its two links, your hand its wrist. SIMULATION ONLY: this file has no
// pulse widths, so nothing here can be turned into a command for real servos (core/desk-arm.js, toPulses, refuses it).
//
// Angles in degrees. Elevation = above level, 90 = straight up. mm on the desk: x = operator's left, y up, z ahead.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined') {
    require('./desk-arm.js');
    require('./world.js');
    require('./robot.js');
    require('./teleop.js'); // createBody; browser pages load all of these by <script>
  }
  const RAD = Math.PI / 180, G = 9.81;

  // PLACEHOLDERS, every number but the servo datasheet: replace them once the real arm is measured.
  // A joint can be taken out of `joints`: its part is then bolted at `mount_deg`. The owner counted 5 joints but listed
  // 4 servos (2x MG996R, MG995, and MG995 on the gripper), so the two wrist joints may not exist.
  const CONFIG = {
    joints: [
      { name: 'base', servo: 'MG996R', min_deg: -90, max_deg: 90, home_deg: 0 }, // + = operator's right
      { name: 'shoulder', servo: 'MG996R', min_deg: -40, max_deg: 140, home_deg: 70 }, // elevation of the upper link
      { name: 'elbow', servo: 'MG995', min_deg: -90, max_deg: 90, home_deg: -80 }, // forearm against upper link, 0 = straight, + = up
      { name: 'wrist_pitch', servo: 'MG995', min_deg: -90, max_deg: 90, home_deg: -40 }, // hand against forearm, + = up
      { name: 'wrist_roll', servo: 'MG995', min_deg: -90, max_deg: 90, home_deg: 0 }, // 0 = jaws side by side
      { name: 'gripper', servo: 'MG995', min_deg: 0, max_deg: 90, home_deg: 45 }, // 0 = closed
    ],
    mount_deg: { base: 0, shoulder: 60, elbow: -60, wrist_pitch: 0, wrist_roll: 0, gripper: 45 },
    // table to shoulder axis, shoulder to elbow axis, elbow to wrist axis, wrist axis to the middle of the closed pads
    arm: { pivot_mm: 100, upper_mm: 105, fore_mm: 100, grip_mm: 120 },
    claw: { open_mm: 55, link_mm: 30, lean_deg: 25, pad_mm: 24, pad_wide_mm: 14, finger_mm: 7 }, // gap when open, finger links and how far they lean in when closed, pads
    clearance: { table_mm: 3, link_mm: 22, base_radius_mm: 48, base_height_mm: 72 }, // half a bracket; the turning base
    // Datasheet, 4.8 V, NOT measured: stall torque and no-load speed. Shops print other numbers, for the MG995 most of all.
    servos: {
      MG996R: { stall_kgcm: 9.4, s_per_60: 0.17, weight_g: 55, size_mm: [40.7, 19.7, 42.9] },
      MG995: { stall_kgcm: 8.5, s_per_60: 0.2, weight_g: 55, size_mm: [40.7, 19.7, 42.9] },
    },
    dead_deg: 0.45, // datasheet dead band, 5 us at 180 deg per 2000 us
    full_effort_deg: 9, // estimate: a servo held this far from its target pushes as hard as it can
    stiffness: 40, // estimate, 1/s: how briskly a servo with a link on it answers
    // chosen from a noisy-operator sorting run, far below the datasheet speeds so that the motion reads as real
    link_deg_s: 75, // base, shoulder, elbow
    hand_deg_s: 90, // wrist
    grip_deg_s: 60, // closing on a cube takes about 0.6 s
    carry_deg_s: 60, // slower with a cube in the claw
    bracket_g: { upper: 30, fore: 30, claw: 70 }, // estimate, without servos
    friction: 0.35, // estimate: bare metal pads on painted wood
  };

  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const sin = (deg) => Math.sin(deg * RAD), cos = (deg) => Math.cos(deg * RAD);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = (v) => { const n = Math.hypot(...v) || 1; return v.map((c) => c / n); };
  // The smallest angle from `from` up to `to` that passes; `to` when none does. ok() must not fail again further up.
  function raise(from, to, ok) {
    if (from >= to || ok(from)) return from;
    if (!ok(to)) return to;
    let [lo, hi] = [from, to];
    for (let i = 0; i < 20; i++) { const mid = (lo + hi) / 2; if (ok(mid)) hi = mid; else lo = mid; }
    return hi;
  }

  function createArm(config = CONFIG) {
    const { arm: A, claw: C, clearance: K, mount_deg: MOUNT } = config;
    const JOINT = Object.fromEntries(config.joints.map((j) => [j.name, j])), NAMES = Object.keys(JOINT);
    const HOME = Object.fromEntries(config.joints.map((j) => [j.name, j.home_deg]));
    const range = (n) => (JOINT[n] ? [JOINT[n].min_deg, JOINT[n].max_deg] : [MOUNT[n], MOUNT[n]]);
    const inRange = (n, deg) => clamp(deg, ...range(n));
    const only = (all) => Object.fromEntries(NAMES.map((n) => [n, all[n]])); // joints this arm really has
    // Elevation of each part, plus what turns it.
    function lean(q) {
      const s = { ...MOUNT, ...q }, fore = s.shoulder + s.elbow;
      return { base: s.base, upper: s.shoulder, fore, hand: fore + s.wrist_pitch, roll: s.wrist_roll, gripper: s.gripper };
    }

    // ---- the claw: two jaws that stay parallel, each on a pair of links ----
    const SHUT = sin(-C.lean_deg), WIDE = Math.asin(C.open_mm / 2 / C.link_mm + SHUT) / RAD, SWING = (WIDE + C.lean_deg) / 90;
    const linkAt = (gripper) => gripper * SWING - C.lean_deg;
    const jaw = (gripper) => ({ out: C.link_mm * (sin(linkAt(gripper)) - SHUT), ahead: C.link_mm * (cos(linkAt(gripper)) - cos(C.lean_deg)) });
    const claw = {
      gripX: A.grip_mm, y: 0, tilt: () => 0, mid: A.grip_mm - 15, size: 55, droop: 60, slab: C.pad_wide_mm / 2,
      lever: (gripper) => C.link_mm * cos(linkAt(gripper)),
      contactAt: (half) => (Math.asin(Math.min(1, half / C.link_mm + SHUT)) / RAD + C.lean_deg) / SWING,
      tipAt: (gripper) => A.grip_mm + jaw(gripper).ahead + C.pad_mm / 2,
      palm: A.grip_mm - C.pad_mm / 2 - 8,
      // outline of both jaws as [ahead of the wrist, right, above], at both edges of the pads, no two points further apart than a cube
      points(gripper) {
        const { out, ahead } = jaw(gripper), list = [];
        for (let x = -C.pad_mm / 2; x <= C.pad_mm / 2 + 0.1; x += C.pad_mm / 6) {
          for (const o of [out, out + C.finger_mm]) for (const s of [-1, 1]) for (const y of [-1, 0, 1]) list.push([A.grip_mm + ahead + x, s * o, (y * C.pad_wide_mm) / 2]);
        }
        return list;
      },
    };

    // ---- where everything is ----
    // Shoulder, elbow and wrist in the upright plane the arm works in: [out from the base axis, up].
    function plane({ upper, fore }) {
      const e = [A.upper_mm * cos(upper), A.pivot_mm + A.upper_mm * sin(upper)];
      return [[0, A.pivot_mm], e, [e[0] + A.fore_mm * cos(fore), e[1] + A.fore_mm * sin(fore)]];
    }
    function frame(q) {
      const l = lean(q), [, , [out, up]] = plane(l), s = sin(l.base), c = cos(l.base), sh = sin(l.hand), ch = cos(l.hand), sr = sin(l.roll), cr = cos(l.roll);
      const right = [-c, 0, -s], above = [s * sh, ch, -c * sh], mix = (a, i, b, j) => a.map((v, k) => v * i + b[k] * j);
      return { at: [-s * out, up, c * out], ahead: [-s * ch, sh, c * ch], right: mix(right, cr, above, sr), up: mix(above, cr, right, -sr) };
    }
    function place(q, [ahead, right, above], f = frame(q)) {
      return [0, 1, 2].map((i) => f.at[i] + ahead * f.ahead[i] + right * f.right[i] + above * f.up[i]);
    }
    const gripPoint = (q) => place(q, [A.grip_mm, 0, 0]);
    function points(q) {
      const { base } = lean(q), out = ([r, up]) => [-sin(base) * r, up, cos(base) * r], [s, e, w] = plane(lean(q));
      return { shoulder: out(s), elbow: out(e), wrist: out(w), grip: gripPoint(q) };
    }
    // Lowest point of the claw, open as wide as it goes so that opening it never hits the table.
    const REACH = A.grip_mm + C.pad_mm / 2, HALF = C.open_mm / 2 + C.finger_mm;
    const clawLow = (hand, roll) => REACH * sin(hand) - Math.abs(cos(hand)) * (HALF * Math.abs(sin(roll)) + (C.pad_wide_mm / 2) * Math.abs(cos(roll)));
    const clear = (upper, fore, hand, roll) => {
      const [, e, w] = plane({ upper, fore });
      return e[1] >= K.link_mm && w[1] >= K.link_mm && w[1] + clawLow(hand, roll) >= K.table_mm;
    };
    // Forearm and hand against the turning base, hand against the upper link.
    function apart({ upper, fore, hand }) {
      const [s, e, w] = plane({ upper, fore }), tip = [w[0] + REACH * cos(hand), w[1] + REACH * sin(hand)];
      const along = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      const offBase = ([x, y]) => Math.abs(x) >= K.base_radius_mm + K.link_mm / 2 || y >= K.base_height_mm + K.link_mm / 2;
      const offUpper = (p) => {
        const d = [e[0] - s[0], e[1] - s[1]], t = clamp(((p[0] - s[0]) * d[0] + (p[1] - s[1]) * d[1]) / (d[0] ** 2 + d[1] ** 2), 0, 1);
        return Math.hypot(p[0] - s[0] - t * d[0], p[1] - s[1] - t * d[1]) >= 1.5 * K.link_mm;
      };
      return [0.25, 0.5, 0.75, 1].every((t) => offBase(along(e, w, t)) && offBase(along(w, tip, t)) && offUpper(along(w, tip, t)));
    }
    function legal(q) {
      const l = lean(q);
      return NAMES.every((n) => q[n] >= JOINT[n].min_deg - 1e-6 && q[n] <= JOINT[n].max_deg + 1e-6)
        && clear(l.upper, l.fore, l.hand, l.roll) && apart(l);
    }

    // ---- poses ----
    // Elevations you ask for -> the nearest pose the arm can take, or null. What it gives up, in order: the hand's tilt,
    // the upper link, and only then the forearm. Your upper arm hangs most of the time and the table is in the way of that.
    function follow(wish) {
      let q = clearTable(wish);
      // legal() also keeps the arm off its own base: lift the upper link just out of the way, rather than freeze
      for (let u = Math.max(wish.upper, range('shoulder')[0]); !q && u < 90; u += 5) {
        const lifted = (a) => clearTable({ ...wish, upper: a });
        if (lifted(u + 5)) q = lifted(raise(u, u + 5, lifted));
      }
      return q;
    }
    function clearTable({ heading, upper, fore, hand, roll }) {
      const [sMin, sMax] = range('shoulder'), [eMin, eMax] = range('elbow'), [wMin, wMax] = range('wrist_pitch');
      const base = inRange('base', heading), turn = inRange('wrist_roll', roll);
      const flat = (f) => Math.min(90, f + wMax); // the hand as far up as it goes: does any hand pose fit?
      let u = clamp(clamp(upper, fore - eMax, fore - eMin), sMin, sMax);
      u = raise(u, Math.min(sMax, fore - eMin, 90), (a) => clear(a, fore, flat(fore), turn));
      let f = clamp(fore, u + eMin, u + eMax);
      f = raise(f, Math.min(90, u + eMax), (a) => clear(u, a, flat(a), turn));
      const h = raise(clamp(hand, f + wMin, f + wMax), flat(f), (a) => clear(u, f, a, turn));
      const q = only({ ...HOME, base, shoulder: u, elbow: f - u, wrist_pitch: h - f, wrist_roll: turn });
      return legal(q) ? q : null;
    }

    // Grip point `radius` out and `height` up with the hand at `tilt` (without a wrist: in line with the forearm), or null.
    function solve(base, radius, height, tilt) {
      if (!JOINT.shoulder || !JOINT.elbow) return null;
      const fixed = !JOINT.wrist_pitch, a = A.upper_mm;
      // without a wrist the forearm and the hand are one stiff piece, bent by mount_deg
      const bx = A.fore_mm + A.grip_mm * cos(MOUNT.wrist_pitch), by = A.grip_mm * sin(MOUNT.wrist_pitch);
      const b = fixed ? Math.hypot(bx, by) : A.fore_mm, skewed = fixed ? Math.atan2(by, bx) / RAD : 0;
      const x = radius - (fixed ? 0 : A.grip_mm * cos(tilt)), y = height - A.pivot_mm - (fixed ? 0 : A.grip_mm * sin(tilt)), d = Math.hypot(x, y);
      if (d >= a + b || d <= Math.abs(a - b)) return null;
      const line = Math.atan2(y, x) / RAD, bend = (k, m) => Math.acos((k * k + d * d - m * m) / (2 * k * d)) / RAD;
      const upper = line + bend(a, b), fore = line - bend(b, a) - skewed;
      const q = only({ ...HOME, base, shoulder: upper, elbow: fore - upper, wrist_pitch: tilt - fore, wrist_roll: 0, gripper: 0 });
      return Math.abs(base - inRange('base', base)) < 1e-6 && legal(q) ? q : null;
    }
    // From above if it can, else as steep as it can. With `slack`, the nearest radius that works.
    function poseAt(base, radius, height, slack = 0) {
      for (let i = 0; i <= 2 * slack; i++) {
        const r = radius + (i % 2 ? -1 : 1) * Math.ceil(i / 2);
        for (let tilt = -90; tilt <= 0; tilt += 10) { const q = solve(base, r, height, tilt); if (q) return q; }
      }
      return null;
    }

    // The older control: [side -1..1, up -1..1, reach 0..1] (CR.deskArm.toRobot) -> the same place in this arm's range.
    const HEIGHT = [20, 220], TILT = [-80, 0], RADII = Array.from({ length: 120 }, (_, i) => 60 + 2.5 * i);
    function toPosition([side, up, reach]) {
      const share = (clamp(up, -1, 1) + 1) / 2, height = HEIGHT[0] + share * (HEIGHT[1] - HEIGHT[0]), tilt = TILT[0] + share * (TILT[1] - TILT[0]);
      const [lo, hi] = range('base'), base = side < 0 ? -side * lo : side * hi, fits = RADII.filter((r) => solve(base, r, height, tilt));
      const q = fits.length && solve(base, fits[0] + clamp(reach, 0, 1) * (fits[fits.length - 1] - fits[0]), height, tilt);
      return q || null;
    }

    // ---- servos ----
    const servo = Object.fromEntries(config.joints.map((j) => {
      const s = config.servos[j.servo];
      return [j.name, { stall: s.stall_kgcm * G * 0.01, speed: 60 / s.s_per_60 }]; // Nm, deg/s
    }));
    // Share of stall torque each servo needs to hold the weight beyond it: a serial arm carries its own servos.
    function weightLoad(q, heldGrams = 0) {
      const l = lean(q), [s, e, w] = plane(l), grams = (n) => (JOINT[n] ? config.servos[JOINT[n].servo].weight_g : 0), on = (d) => w[0] + d * cos(l.hand);
      const parts = [[config.bracket_g.upper, e[0] / 2], [grams('elbow'), e[0]], [config.bracket_g.fore, (e[0] + w[0]) / 2], [grams('wrist_pitch'), w[0]],
        [grams('wrist_roll'), on(0.25 * A.grip_mm)], [config.bracket_g.claw + grams('gripper'), on(0.6 * A.grip_mm)], [heldGrams, on(A.grip_mm)]];
      const need = { shoulder: [s[0], 0], elbow: [e[0], 2], wrist_pitch: [w[0], 4] };
      return Object.fromEntries(NAMES.map((n) => {
        if (!need[n]) return [n, 0];
        const [axis, first] = need[n], torque = parts.slice(first).reduce((sum, [g, x]) => sum + g * (x - axis), 0) * G * 1e-6;
        return [n, Math.abs(torque) / servo[n].stall];
      }));
    }
    const lifts = { shoulder: 1, elbow: 1, wrist_pitch: 1 }; // + = up

    // lift: how far above a cube's middle the pads take it, so that their tips stay off the table. depth: your reach is
    // copied less well than your direction, so it counts for less when the assist decides which cube you mean.
    // The ring is a compromise: a copied arm reaches further out, but there the claw cannot come down on a cube.
    // Without a wrist the claw only comes down further out, so the ring follows what this arm can do.
    const desk = { cube: 30, lift: 4, table: [500, 420, 60], ring: 230, spread: 12, gaps: [21, 53], apart: 18, binRing: 230, bins: [-75, 0, 75],
      pick: 70, keep: 100, cancel: 130, bin: 70, binKeep: 100, still: 25, depth: 0.5, below: 150, hover: 60, carry: 75, drop: 68, open: 80, openDrop: 85, direct: true };
    const picks = RADII.filter((r) => [desk.cube / 2 + desk.lift, desk.hover + desk.lift, desk.drop, desk.carry].every((h) => poseAt(range('base')[0], r, h)));
    if (picks.length) desk.ring = desk.binRing = clamp(desk.ring, picks[0] + 20, Math.max(picks[0] + 20, picks[picks.length - 1] - 20));

    return { config, HOME, range, lean, points, frame, place, gripPoint, legal, follow, poseAt, toPosition, weightLoad, claw, jaw, linkAt, servo, lifts,
      joints: config.joints, dead: () => config.dead_deg, effort: () => config.full_effort_deg,
      pace: (n, holding) => n === 'gripper' ? config.grip_deg_s : (n.startsWith('wrist') ? config.hand_deg_s : config.link_deg_s) * (holding ? config.carry_deg_s / config.link_deg_s : 1), together: true,
      stiffness: config.stiffness, friction: config.friction, desk };
  }

  // ---- copy my arm ----
  const HOLD_HEADING = 0.3; // horizontal reach, in bone lengths: with less, the arm hangs and points nowhere, so the base waits
  const SMOOTH = { cutoff: 1, beta: 1 }, HAND_SMOOTH = { cutoff: 0.8, beta: 0.8 }; // One Euro, on directions
  const toDesk = (a, b) => unit([a.x - b.x, a.y - b.y, a.z - b.z]); // from a to b as [right, up, ahead]: createBody has x left, y down, z back
  const elevation = (v) => Math.asin(clamp(v[1] / (Math.hypot(...v) || 1), -1, 1)) / RAD;

  // Directions of your arm in your own upright frame -> what the robot's parts should do.
  function wishFrom(upper, fore, last = { heading: 0 }) {
    const right = upper[0] + fore[0], ahead = Math.max(0, upper[2] + fore[2]); // behind you is out of the robot's range
    return { heading: Math.hypot(right, ahead) < HOLD_HEADING ? last.heading : Math.atan2(right, ahead) / RAD, upper: elevation(upper), fore: elevation(fore) };
  }
  // hand: wrist to middle knuckle; across: index to little knuckle, level when the palm faces down.
  function wristFrom(hand, across, heading, lastRoll = 0) {
    const tilt = elevation(hand), s = sin(heading), c = cos(heading);
    const right = [c, 0, -s], above = [-s * sin(tilt), cos(tilt), -c * sin(tilt)];
    const roll = Math.atan2(dot(across, above), dot(across, right)) / RAD;
    return { hand: tilt, roll: roll - 180 * Math.round((roll - lastRoll) / 180) }; // the jaws look the same after half a turn
  }

  function createCopier(arm) {
    const D = CR.deskArm, body = CR.teleop.createBody(), steady = D.createFilter(SMOOTH), steadyHand = D.createFilter(HAND_SMOOTH);
    let wish = { heading: 0, hand: 0, roll: 0 };
    // -> { wish, angles } (angles without the gripper), or null while finding you again or when no pose is near: keep the last one
    return (poseResult, handResult, size, seconds) => {
      const world = poseResult.worldLandmarks[0], image = poseResult.landmarks[0], n = D.nearestHand(poseResult, handResult);
      const found = handResult?.worldLandmarks?.[n];
      // the hand comes in camera axes; createBody turns every landmark it is given into yours, so it goes along behind the 33 of the body
      const w = body(found ? [...world, ...found] : world, found ? [...image, ...handResult.landmarks[n]] : image, size), at = (i) => w[world.length + i];
      const arms = steady([...toDesk(w[12], w[14]), ...toDesk(w[14], w[16])], seconds);
      const hand = found && steadyHand([...toDesk(at(0), at(9)), ...toDesk(at(5), at(17))], seconds);
      if (!arms) return null;
      wish = { ...wish, ...wishFrom(arms.slice(0, 3), arms.slice(3), wish) };
      if (hand) {
        const { roll, ...tilt } = wristFrom(hand.slice(0, 3), hand.slice(3), wish.heading, wish.roll), [lo, hi] = arm.range('wrist_roll');
        wish = { ...wish, ...tilt, roll: roll > hi + 20 ? roll - 180 : roll < lo - 20 ? roll + 180 : roll };
      }
      const angles = arm.follow(wish);
      return angles && { wish, angles };
    };
  }

  CR.deskArmMetal = { CONFIG, createArm, createCopier, wishFrom, wristFrom };
  if (typeof module !== 'undefined') module.exports = CR;
})();
