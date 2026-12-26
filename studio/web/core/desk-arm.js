// Desk arm maths: your right arm (MediaPipe) -> the 4-servo MeArm-style kit. Pure maths, no camera, no port.
// Port of the Python in Projects/robot-arm (retarget, profile_fit, ik, link, main.human_target); that code and
// its config.json are the source of truth, test/fixtures/desk-arm-parity.json holds its answers.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  // PLACEHOLDERS until the real arm is measured. List order = PCA9685 channel 0-3.
  const CONFIG = {
    joints: [
      { name: 'base', servo: 'MG90S', min_deg: -90, max_deg: 90, us_min: 510, us_max: 2490, home_deg: 0 },
      { name: 'shoulder', servo: 'MG90S', min_deg: 90, max_deg: 180, us_min: 1005, us_max: 1995, home_deg: 135 },
      { name: 'elbow', servo: 'MG90S', min_deg: 45, max_deg: 135, us_min: 1005, us_max: 1995, home_deg: 90 },
      { name: 'gripper', servo: 'MG90S', min_deg: 0, max_deg: 90, us_min: 1400, us_max: 1600, home_deg: 45 },
    ],
    link_us: { sign: -1, min: -300, max: 1200 }, // us(shoulder) + sign * us(elbow) where the rods do not bind
    arm: { upper_mm: 80, fore_mm: 80, pivot_mm: 60 },
  };
  const HOME = Object.fromEntries(CONFIG.joints.map((j) => [j.name, j.home_deg]));
  // Used until you train: the range people really use when gesturing, not the most an arm can do.
  // side: your hand in front of your breastbone is about -0.3, and reaching across is harder than reaching out.
  const DEFAULT_PROFILE = { up: [-0.8, 0.4], reach: [0.2, 0.9], side: [-0.35, 0.05, 0.6], pinch: [0.25, 1.2] };
  const STEPS = [
    ['low', 'point', 'Right hand as LOW as you will use it'],
    ['high', 'point', 'Right hand as HIGH as you can'],
    ['forward', 'point', 'Arm STRAIGHT FORWARD, shoulder height'],
    ['chest', 'point', 'Hand pulled in to your RIGHT CHEST'],
    ['right', 'point', 'Arm out to your RIGHT'],
    ['left', 'point', 'Hand across to your LEFT'],
    ['pinched', 'pinch', 'Hold hand up and PINCH thumb and finger'],
    ['open', 'pinch', 'Hold hand up and OPEN thumb and finger wide'],
  ].map(([name, kind, title]) => ({ name, kind, title }));

  const L_SHOULDER = 11, R_SHOULDER = 12, R_ELBOW = 14, R_WRIST = 16;
  const MIN_VISIBILITY = 0.6;
  const HAND_NEAR = 0.15; // image units: further than this from the right wrist is someone's other hand
  const SMALLEST = { up: 0.4, reach: 0.2, side: 0.15, pinch: 0.2 }; // so a bad recording cannot make the robot twitchy
  const MARGIN = 0.05; // the robot reaches its limit slightly before you reach yours
  const TABLE_CLEARANCE_MM = 10;
  const EDGE_MM = 2; // stay just inside the outermost heights, where only one pose exists
  const GAP = 0.5, MIN_CUTOFF = 1, BETA = 0.5;
  const RAD = Math.PI / 180;

  // numpy.interp: xp increasing, clamped at both ends.
  function interp(x, xp, fp) {
    if (Number.isNaN(x)) return NaN;
    let hi = xp.length - 1;
    if (x >= xp[hi]) return fp[hi];
    if (x <= xp[0]) return fp[0];
    let lo = 0;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xp[mid] <= x) lo = mid;
      else hi = mid;
    }
    return ((fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])) * (x - xp[lo]) + fp[lo];
  }

  const sub = (a, b) => [a.x - b.x, a.y - b.y, a.z - b.z];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const dist = (a, b) => Math.hypot(...sub(a, b));

  // [right, up, forward] of the wrist from the shoulder, in arm lengths (removes body size and camera distance).
  function handPosition(w) {
    const needed = [L_SHOULDER, R_SHOULDER, R_ELBOW, R_WRIST].map((i) => w[i]);
    if (!needed.every((p) => p && p.visibility >= MIN_VISIBILITY && Number.isFinite(p.x + p.y + p.z))) return null;
    const [ls, rs, elbow, wrist] = needed;
    // Up is the camera's vertical, so the camera must be level (hips jump when they leave the view).
    const up = [0, -1, 0], across = sub(rs, ls), lift = dot(across, up);
    const flat = across.map((v, i) => v - up[i] * lift);
    const right = flat.map((v) => v / (Math.hypot(...flat) + 1e-9));
    const forward = [up[1] * right[2] - up[2] * right[1], up[2] * right[0] - up[0] * right[2], up[0] * right[1] - up[1] * right[0]];
    const length = dist(elbow, rs) + dist(wrist, elbow);
    const reach = sub(wrist, rs).map((v) => v / (length + 1e-9));
    // Behind the body is out of the robot's range.
    return [dot(reach, right), dot(reach, up), Math.max(dot(reach, forward), 0)];
  }

  // Index of the hand on the right wrist, or -1.
  function nearestHand(poseResult, handResult) {
    const wrist = poseResult.landmarks[0][R_WRIST];
    let nearest = -1, best = HAND_NEAR ** 2;
    (handResult?.landmarks ?? []).forEach((h, i) => {
      const d = (h[0].x - wrist.x) ** 2 + (h[0].y - wrist.y) ** 2;
      if (d < best) [nearest, best] = [i, d];
    });
    return nearest;
  }

  // Un-mirrored frames only, otherwise left and right swap.
  function observe(poseResult, handResult) {
    const world = poseResult?.worldLandmarks?.[0], image = poseResult?.landmarks?.[0];
    if (!world || !image) return { problem: 'nobody in view' };
    const point = handPosition(world), wrist = image[R_WRIST];
    // Off-screen or hidden joints are guesses by the tracker, often badly wrong.
    if (!point || !(wrist.x >= 0 && wrist.x <= 1 && wrist.y >= 0 && wrist.y <= 1)) {
      return { problem: 'move back: show both shoulders, right elbow and hand' };
    }
    const seen = { point, joints: [R_SHOULDER, R_ELBOW, R_WRIST].map((i) => ({ x: image[i].x, y: image[i].y })) };
    // Use the hand nearest the right wrist, so the left hand cannot steer the gripper.
    const hand = handResult?.worldLandmarks?.[nearestHand(poseResult, handResult)];
    if (hand) {
      const pinch = dist(hand[4], hand[8]) / (dist(hand[9], hand[0]) + 1e-9); // thumb-index gap in palm lengths
      if (Number.isFinite(pinch)) seen.pinch = pinch;
    }
    return seen;
  }

  // Median of 3 (drops single bad frames), then One Euro (steady when still, quick when moving).
  // null until 3 readings have arrived, also after tracking was lost for GAP seconds.
  function createFilter({ cutoff = MIN_CUTOFF, beta = BETA } = {}) {
    let recent = [], value = null, speed = 0, time = null;
    return (point, seconds) => {
      let dt = time === null ? 1 / 30 : Math.max(seconds - time, 1e-3);
      if (dt > GAP) [recent, speed, dt] = [[], 0, 1 / 30];
      time = seconds;
      recent = [...recent.slice(-2), [...point]];
      if (recent.length < 3) return null;
      const target = point.map((_, i) => recent.map((p) => p[i]).sort((a, b) => a - b)[1]);
      value = value ?? target;
      const alpha = (hz) => 1 / (1 + 1 / (2 * Math.PI * hz * dt));
      speed += alpha(1) * (Math.hypot(...target.map((t, i) => t - value[i])) / dt - speed);
      const a = alpha(cutoff + beta * speed);
      value = value.map((v, i) => v + a * (target[i] - v));
      return [...value];
    };
  }

  const sidewaysAndReach = ([right, , forward]) => [right, Math.hypot(right, forward)];

  // poses: {low, high, forward, chest, right, left: [right, up, forward]; pinched, open: ratio}
  function fit(poses) {
    const missing = STEPS.filter((s) => poses?.[s.name] === undefined).map((s) => s.name);
    if (missing.length) throw new Error(`Missing training poses: ${missing.join(', ')}`);
    const side = (k) => sidewaysAndReach(poses[k])[0], reach = (k) => sidewaysAndReach(poses[k])[1];
    const ends = {
      up: [poses.low[1], poses.high[1]],
      reach: [reach('chest'), Math.max(reach('forward'), reach('right'))],
      side: [side('left'), side('forward'), side('right')],
      pinch: [poses.pinched, poses.open],
    };
    const advice = { up: 'lowest and highest hand', reach: 'hand at chest and arm stretched forward',
      side: 'hand left, in front and right', pinch: 'pinched and open fingers' };
    return Object.fromEntries(Object.entries(ends).map(([name, values]) => {
      // written as !(>=) so that NaN is refused too
      if (values.slice(1).some((v, i) => !(v - values[i] >= SMALLEST[name]))) {
        throw new Error(`Those poses looked too similar: ${advice[name]}`);
      }
      const first = values[0], last = values[values.length - 1], inset = MARGIN * (last - first);
      return [name, [first + inset, ...values.slice(1, -1), last - inset]];
    }));
  }

  // Hand position -> [side -1..1, up -1..1, reach 0..1] within your own range.
  function toRobot(point, profile) {
    const [right, reach] = sidewaysAndReach(point);
    return [interp(right, profile.side, [-1, 0, 1]), interp(point[1], profile.up, [-1, 1]), interp(reach, profile.reach, [0, 1])];
  }

  const grip = (ratio, profile) => interp(ratio, profile.pinch, [0, 90]);

  const byName = (config) => Object.fromEntries(config.joints.map((j) => [j.name, j]));
  const toUs = (joint, deg) => interp(deg, [joint.min_deg, joint.max_deg], [joint.us_min, joint.us_max]);
  // False where the rods would bind (1 us allowed for rounding), and for NaN.
  const linkOk = (shoulderUs, elbowUs, link) => {
    const total = shoulderUs + link.sign * elbowUs;
    return total >= link.min - 1 && total <= link.max + 1;
  };
  const linspace = (from, to, n) => Array.from({ length: n }, (_, i) => (i === n - 1 ? to : i * ((to - from) / (n - 1)) + from));

  // Hand -> joint angles, scaled so that every result is within the arm's real limits. Shoulder and elbow are
  // measured from straight down; the elbow is the forearm's angle to the table, because rods drive it that way.
  function createMapper(config) {
    const { base, shoulder, elbow } = byName(config);
    const { upper_mm: upper, fore_mm: fore, pivot_mm: pivot } = config.arm;
    // Precomputed: this runs every video frame.
    const table = linspace(shoulder.min_deg, shoulder.max_deg, 1801).map((s) => (
      { s, us: toUs(shoulder, s), out: upper * Math.sin(s * RAD), down: upper * Math.cos(s * RAD) }));
    const elbowDeg = [elbow.min_deg, elbow.max_deg], elbowUs = [elbow.us_min, elbow.us_max]; // no allocation per pose
    const allowed = (t, e) => e >= elbow.min_deg && e <= elbow.max_deg && t.s >= e // s >= e: elbow up
      && linkOk(t.us, interp(e, elbowDeg, elbowUs), config.link_us);

    let low = Infinity, high = -Infinity;
    const elbows = linspace(elbow.min_deg, elbow.max_deg, 181);
    for (let i = 0; i < table.length; i += 10) {
      for (const e of elbows) {
        if (!allowed(table[i], e)) continue;
        const height = -table[i].down - fore * Math.cos(e * RAD);
        low = Math.min(low, height);
        high = Math.max(high, height);
      }
    }
    if (low > high) throw new Error('config: no shoulder/elbow pose satisfies the limits');
    low = Math.max(low, TABLE_CLEARANCE_MM - pivot) + EDGE_MM;
    high -= EDGE_MM;

    return ([right, up, extend]) => {
      const height = interp(up, [-1, 1], [low, high]);
      // Every allowed pose at this height. Reach only shrinks as the shoulder angle grows, so walk it backwards.
      const s = [], e = [], reaches = [];
      for (let i = table.length - 1; i >= 0; i--) {
        const t = table[i], cosine = -(height + t.down) / fore;
        if (!(Math.abs(cosine) <= 1)) continue;
        const angle = Math.acos(cosine) / RAD;
        if (!allowed(t, angle)) continue;
        s.push(t.s);
        e.push(angle);
        reaches.push(t.out + fore * Math.sin(angle * RAD));
      }
      if (!s.length) throw new Error(`No pose reaches height ${height}`);
      const wanted = interp(extend, [0, 1], [reaches[0], reaches[reaches.length - 1]]);
      return { base: interp(right, [-1, 0, 1], [base.min_deg, 0, base.max_deg]),
        shoulder: interp(wanted, reaches, s), elbow: interp(wanted, reaches, e) };
    };
  }

  // Python's round(): halves go to the even pulse.
  const roundEven = (x) => (x % 1 === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));

  // Pulses in channel order. Refuses anything that is not a number, or a pair that would bind the rods.
  function toPulses(angles, config) {
    const pulses = config.joints.map((j) => roundEven(toUs(j, angles[j.name])));
    const named = Object.fromEntries(config.joints.map((j, i) => [j.name, pulses[i]]));
    if (!pulses.every(Number.isFinite) || !linkOk(named.shoulder, named.elbow, config.link_us)) {
      throw new Error(`Rods would bind at ${JSON.stringify(named)}: check link_us and home_deg`);
    }
    return pulses;
  }

  // 'S,p0,..,p3*XX\n' where XX is the XOR of every character before '*'.
  function frame(pulses) {
    const body = `S,${pulses.join(',')}`;
    const check = [...body].reduce((x, c) => x ^ c.charCodeAt(0), 0);
    return `${body}*${check.toString(16).toUpperCase().padStart(2, '0')}\n`;
  }

  CR.deskArm = { CONFIG, HOME, DEFAULT_PROFILE, STEPS, observe, nearestHand, createFilter, fit, toRobot, grip, createMapper, toPulses, frame };
  if (typeof module !== 'undefined') module.exports = CR;
})();
