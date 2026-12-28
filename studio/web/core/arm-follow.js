// Arm control shared by the simulation and the real arm: where is your right hand, seen from your right shoulder, and
// which joint angles put the claw there.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const PINCH = 0.35, RELEASE = 0.55; // thumb-index gap in palm lengths

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const sub = (a, b) => [a.x - b.x, a.y - b.y, a.z - b.z];
  const len = (v) => Math.hypot(...v);

  // -> {hand: {x your right, y up, z forward} in arm lengths, closed} or null when your arm is not seen.
  // Takes the un-mirrored picture. Body size and distance to the camera do not matter.
  function read(poseResult, handResult, closed = false, { stable = true } = {}) {
    const image = poseResult?.landmarks?.[0], world = poseResult?.worldLandmarks?.[0];
    if (!image || !world) return null;
    const wrist = image[16];
    const minConfidence = stable ? 0.55 : 0.5;
    if ([12, 14, 16].some((i) => (image[i].visibility ?? 1) < minConfidence || (image[i].presence ?? 1) < minConfidence)
      || !(wrist.x >= 0 && wrist.x <= 1 && wrist.y >= 0 && wrist.y <= 1)) return null;
    const arm = len(sub(world[12], world[14])) + len(sub(world[16], world[14])) + 1e-9, h = sub(world[16], world[12]);
    const near = (handResult?.landmarks ?? []).findIndex((h, i) => {
      const category = handResult?.handedness?.[i]?.[0];
      return (!stable || !category || (category.score ?? 1) >= 0.55)
        && Math.hypot(h[0].x - wrist.x, h[0].y - wrist.y) < 0.15;
    });
    const hand = handResult?.worldLandmarks?.[near];
    if (hand) {
      const gap = len(sub(hand[4], hand[8])) / (len(sub(hand[9], hand[0])) + 1e-9);
      closed = gap < (closed ? RELEASE : PINCH);
    }
    return { hand: { x: -h[0] / arm, y: -h[1] / arm, z: -h[2] / arm }, closed };
  }

  // One Euro filter (Casiez et al. 2012): steady when you hold still, quick when you move.
  function oneEuro({ cutoff = 0.8, beta = 1.5 } = {}) {
    let x = null, dx = 0, t = 0;
    const alpha = (hz, dt) => 1 / (1 + 1 / (2 * Math.PI * hz * dt));
    return (value, seconds) => {
      if (x === null || seconds - t > 0.5) { x = value; dx = 0; t = seconds; return x; }
      const dt = Math.max(seconds - t, 1e-3);
      t = seconds;
      dx += alpha(1, dt) * ((value - x) / dt - dx);
      x += alpha(cutoff + beta * Math.abs(dx), dt) * (value - x);
      return x;
    };
  }

  function createFollower({ stable = true } = {}) {
    const posePointFilters = { image: new Map(), world: new Map() }, handPointFilters = new Map();
    const filterPoint = (point, cache, index, seconds) => {
      if (!point || ![point.x, point.y, point.z].every(Number.isFinite)) return point;
      if (!cache.has(index)) cache.set(index, [oneEuro(), oneEuro(), oneEuro()]);
      const filters = cache.get(index);
      return { ...point, x: filters[0](point.x, seconds), y: filters[1](point.y, seconds), z: filters[2](point.z, seconds) };
    };
    const smooth = (pose, hand, seconds) => {
      if (!stable) return [pose, hand];
      let filteredPose = pose;
      if (pose?.landmarks?.[0] && pose?.worldLandmarks?.[0]) {
        const image = [...pose.landmarks[0]], world = [...pose.worldLandmarks[0]];
        for (const index of [12, 14, 16]) {
          image[index] = filterPoint(image[index], posePointFilters.image, index, seconds);
          world[index] = filterPoint(world[index], posePointFilters.world, index, seconds);
        }
        filteredPose = { ...pose, landmarks: [image], worldLandmarks: [world] };
      }
      let filteredHand = hand;
      if (hand?.landmarks?.length) {
        filteredHand = { ...hand, landmarks: hand.landmarks.map((points, handIndex) => points.map((point, index) =>
          filterPoint(point, handPointFilters, `${handIndex}:${index}`, seconds))) };
        if (hand.worldLandmarks?.length) filteredHand.worldLandmarks = hand.worldLandmarks.map((points, handIndex) => points.map((point, index) =>
          filterPoint(point, handPointFilters, `${handIndex}:${index}:world`, seconds)));
      }
      return [filteredPose, filteredHand];
    };
    let closed = false, middle = 0, x = null, previous = null, previousAt = null;
    const follow = (poseResult, handResult, seconds) => {
      const raw = read(poseResult, handResult, closed, { stable });
      if (!raw) { if (previousAt !== null && seconds - previousAt > 0.5) { previous = null; previousAt = null; } return null; }
      const dt = previousAt === null ? 0 : Math.max(1 / 120, seconds - previousAt);
      const jump = previous && Math.hypot(raw.hand.x - previous.x, raw.hand.y - previous.y, raw.hand.z - previous.z);
      // A single implausible pose is dropped; fast real movement remains allowed.
      if (stable && jump !== undefined && jump > Math.max(0.35, 4 * dt)) return null;
      previous = raw.hand; previousAt = seconds;
      const [filteredPose, filteredHand] = smooth(poseResult, handResult, seconds);
      const seen = read(filteredPose, filteredHand, closed, { stable });
      if (!seen) return null;
      x = seen.hand.x;
      closed = seen.closed;
      return { hand: { x: x - middle, y: seen.hand.y, z: seen.hand.z }, closed };
    };
    // "straight ahead" is wherever your hand is now; false if your arm is not seen
    follow.setNeutral = () => (x === null ? false : ((middle = x), true));
    return follow;
  }

  // --- put the claw where the hand is. 1 unit = 10 cm ---
  const SHOULDER_Y = 0.85, LINKS = [1.05, 0.95, 1.45], MAX_FOLD = 2.6, WRIST_SHARE = 0.3;

  // hand -> claw point: x right, y up, z forward. Kept above the table, and outside the base disc when low.
  function clawTarget({ x, y, z }, floor = 0.4) {
    const Y = clamp(2.2 + 3 * y, floor, 4.2), X = 3.4 * x;
    let Z = 1.2 + 1.2 * clamp(z, 0, 1);
    const free = 1.4 * clamp((4 - Y) / 2, 0, 1); // needed distance from the middle
    if (Math.hypot(X, Z) < free) Z = Math.sqrt(free * free - X * X);
    return { x: X, y: Y, z: Z };
  }

  // claw point -> joint angles. The elbow is always on top, so a near, low claw makes an upside-down V.
  function solve({ x, y, z }, { maxFold = MAX_FOLD, wristShare = WRIST_SHARE } = {}) {
    const chain = (fold) => {
      const angles = [0, fold, fold * (1 + wristShare)];
      return [0, 1].map((k) => LINKS.reduce((sum, l, i) => sum + l * (k ? Math.sin(angles[i]) : Math.cos(angles[i])), 0));
    };
    const out = Math.hypot(x, z), up = y - SHOULDER_Y, far = Math.hypot(out, up);
    let lo = 0, hi = maxFold; // more fold = shorter
    for (let i = 0; i < 30; i++) { const mid = (lo + hi) / 2; if (Math.hypot(...chain(mid)) > far) lo = mid; else hi = mid; }
    const [along, across] = chain(lo);
    return { yaw: Math.atan2(x, z), shoulder: Math.atan2(out, up) - Math.atan2(across, along), elbow: lo, wrist: lo * wristShare };
  }

  CR.armFollow = { read, oneEuro, createFollower, clawTarget, solve, SHOULDER_Y, LINKS };
  if (typeof module !== 'undefined') module.exports = CR;
})();
