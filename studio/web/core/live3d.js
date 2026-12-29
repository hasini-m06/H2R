// Live 2D -> 3D from one ordinary RGB camera, one frame at a time (webcam or recorded video, same code).
//
// 1. Four clicked corners of a rectangle of known size give the table pose and, when the camera is tilted enough, the
//    focal length (plane constraints, Zhang 2000). The zones, equal squares of known size, then correct the clicks.
// 2. A blob is a cube or a flat target zone by comparing its pixel area with what each would cover at that spot.
// 3. A carried cube's place and height come from fitting its outline, with pixels hidden by fingers or merged with its own
//    zone counted as unknown (outline fit below). How sharp the fit is sets its weight.
//    The hand's apparent size gives a second height. Both sizes are off by a share that stays the same during one carry;
//    the carry starts and ends on the table, which tells how much (joint filter below, Rauch et al. 1965 for recordings).
// 4. The zones do not move, so their common pixel shift is camera motion and is taken out.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const L = () => CR.lift3d;

  const COLORS = ['red', 'blue', 'yellow'];
  const FOURTH_COLOR = 'lime';
  const CODE = { red: 2, blue: 3, yellow: 4, lime: 6 };
  const DEFAULTS = { cube: 0.05, zone: 0.105, reach: 0.5 }; // m: cube edge, zone edge, half-width of the watched area
  const MAX_CARRY = 0.5;       // m above the table
  const AREA_TOL = Math.log(2); // a blob may be half to twice the predicted area
  const MOVED = 0.035;         // m on the table plane before a cube counts as picked up
  const STILL = 0.012, STILL_S = 0.35;
  const ZONE_HITS = 6, LIFT_HITS = 2, HAND_GAP = 0.6; // HAND_GAP: hand-to-cube distance in palm lengths
  const SCALE = [0.6, 1.8];    // believable hand scale corrections
  const GONE_S = 1;            // s without a sight of a cube, no hand there, before it is taken to be on its own zone
  const MAX_DT = 0.2;          // s one frame can add to that: a pause or a hidden tab is not time spent looking
  const BACK_HITS = 5;         // frames a cube-sized blob must show at its old place to withdraw such a guess
  const FOUND_S = 1;           // s a cube must lie still away from its zone to overrule a placement nobody saw
  const SINK_S = 0.2;          // s, how fast a hidden cube is taken to go down onto its own zone
  const MAX_SHIFT = 0.1;       // of the longer image side: beyond this the corners must be clicked again

  // Real paper and plastic under room light (measured on the team's clips), wider than lift3d.classify.
  function classify(r, g, b) {
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    if (max < 75 || max - min < 0.3 * max) return 0;
    const [h, s, v] = L().hsv(r, g, b);
    if (h >= 338 || h <= 5) return s > 0.45 ? CODE.red : 0;
    if (h >= 176 && h <= 238) return CODE.blue;
    if (h >= 37 && h < 61) return s > 0.55 && v > 0.45 ? CODE.yellow : 0;
    if (h >= 61 && h <= 95) return s > 0.35 && v > 0.4 ? CODE.lime : 0;
    return 0;
  }

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const med = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));
  const dxz = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

  // Focal length from one homography, or null when the view is too close to straight down to tell.
  function focalFrom(H, w, h) {
    const cx = w / 2, cy = h / 2, a = [H[0] - cx * H[6], H[3] - cy * H[6]], b = [H[1] - cx * H[7], H[4] - cy * H[7]];
    const A = [a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2], B = [H[6] * H[7], H[6] ** 2 - H[7] ** 2];
    const f = Math.sqrt(-(A[0] ** 2 + A[1] ** 2) / (A[0] * B[0] + A[1] * B[1]));
    return f > 0.5 * Math.max(w, h) && f < 2 * Math.max(w, h) ? f : null;
  }

  // corners: far-left, far-right, near-right, near-left pixels of a rectangle size = [width, depth] metres.
  function calibrate(corners, size, w, h) {
    const [sx, sz] = size, plane = [[-sx / 2, -sz / 2], [sx / 2, -sz / 2], [sx / 2, sz / 2], [-sx / 2, sz / 2]];
    const cross = corners.map((p, i) => {
      const q = corners[(i + 1) % 4], r = corners[(i + 2) % 4];
      return (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]);
    });
    if (!cross.every((c) => c > 1)) return null; // wrong order, mirrored, or not a proper four-sided shape
    const H = L().homography(plane, corners), side = Math.max(w, h);
    if (!H) return null;
    const starts = [FOCAL * side, focalFrom(H, w, h)].filter(Boolean).map((f) => L().calibrate(plane, corners, { f, cx: w / 2, cy: h / 2 })).filter(Boolean);
    return adjust(starts, { plane, corners, w, h });
  }

  // Least squares over camera pose, focal length and zone size (Gauss-Newton with damping). Everything known is weighed
  // by how far it can be trusted: hand clicks, a typical focal length, and zones being equal squares of a given size.
  // A straight-down view cannot reveal the focal length; there the prior keeps it sensible instead of noise setting it.
  const FOCAL = 0.8; // typical, x the longer image side
  const SIGMA = { click: 1.5 / 320, focal: 0.15, zoneSize: 0.05, zoneArea: 0.05, zoneAspect: 0.1, zoneSkew: 0.05 };
  function adjust(starts, facts) {
    const { plane, corners, w, h, squares = [], zone } = facts, side = Math.max(w, h);
    const unit = (a) => a.map((v) => v / Math.hypot(...a)), minus = (a, b, k) => a.map((v, i) => v - k * b[i]);
    const crossP = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const moved = (c, d) => { // rotation (3), translation (3), log focal
      const turn = (v) => { const k = crossP(d, v), kk = crossP(d, k); return v.map((x, i) => x + k[i] + kk[i] / 2); };
      const n = unit(turn(c.n)), r1 = unit(minus(turn(c.r1), n, dot(turn(c.r1), n))), r2 = crossP(r1, n).map((x) => x * Math.sign(dot(crossP(r1, n), c.r2)));
      return { ...c, n, r1, r2, t: c.t.map((v, i) => v + d[3 + i]), intr: { ...c.intr, f: c.intr.f * Math.exp(d[6]) } };
    };
    const residuals = (c, s) => {
      const out = [Math.log(c.intr.f / (FOCAL * side)) / SIGMA.focal, s / SIGMA.zoneSize];
      plane.forEach(([x, z], i) => { const p = L().projectPoint(c, x, z, 0); out.push((p[0] - corners[i][0]) / (SIGMA.click * side), (p[1] - corners[i][1]) / (SIGMA.click * side)); });
      for (const q of squares) {
        const m = squareMoments(c, onPlane(c, q.u, q.v, 0), zone * Math.exp(s)), skew = (k) => k[1] / Math.sqrt(k[0] * k[2]);
        out.push(Math.log(q.n / m.n) / SIGMA.zoneArea, (Math.log(q.cov[0] / q.cov[2]) - Math.log(m.cov[0] / m.cov[2])) / SIGMA.zoneAspect, (skew(q.cov) - skew(m.cov)) / SIGMA.zoneSkew);
      }
      return out;
    };
    const cost = (r) => { const v = r.reduce((a, x) => a + x * x, 0); return Number.isFinite(v) ? v : Infinity; };
    let best = null;
    for (const start of starts) {
      let c = moved(start, [0, 0, 0, 0, 0, 0, 0]), s = 0, r = residuals(c, s), damp = 1e-3;
      for (let step = 0; step < 40 && damp < 1e6; step++) {
        const J = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => { const d = Array(8).fill(0); d[k] = 1e-5; return residuals(moved(c, d), s + d[7]).map((v, i) => (v - r[i]) / 1e-5); });
        const A = J.map((a, i) => J.map((b, j) => a.reduce((x, v, k) => x + v * b[k], 0) * (i === j ? 1 + damp : 1))), g = J.map((a) => -a.reduce((x, v, k) => x + v * r[k], 0));
        const d = L().solve(A, g);
        if (!d) break;
        const next = moved(c, d), rn = residuals(next, s + d[7]), gain = cost(r) - cost(rn);
        if (gain > 0) { [c, s, r] = [next, s + d[7], rn]; damp /= 5; if (gain < 1e-6) break; } else damp *= 5;
      }
      if (Number.isFinite(cost(r)) && (!best || cost(r) < best.cost)) best = { c, cost: cost(r), zone: zone && zone * Math.exp(s) };
    }
    if (!best) return null;
    const tilt = Math.acos(Math.min(1, Math.abs(best.c.n[2]))) * (180 / Math.PI);
    return { ...best.c, w, h, facts, tilt, zone: best.zone, focalSource: tilt > 20 ? 'fitted' : 'assumed' };
  }

  // Pixel count and spread of a flat square of edge s at p, from its projected outline.
  function squareMoments(cal, p, s) {
    const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => L().projectPoint(cal, p.x + (a * s) / 2, p.z + (b * s) / 2, 0));
    const o = q[0], tri = [[1, 2], [2, 3]].map(([i, j]) => [[0, 0], [q[i][0] - o[0], q[i][1] - o[1]], [q[j][0] - o[0], q[j][1] - o[1]]]);
    let n = 0, u = 0, v = 0, uu = 0, uv = 0, vv = 0;
    for (const [, a, b] of tri) {
      const k = (a[0] * b[1] - a[1] * b[0]) / 2;
      n += k; u += (k * (a[0] + b[0])) / 3; v += (k * (a[1] + b[1])) / 3;
      uu += (k * (a[0] ** 2 + b[0] ** 2 + a[0] * b[0])) / 6; vv += (k * (a[1] ** 2 + b[1] ** 2 + a[1] * b[1])) / 6;
      uv += (k * (2 * a[0] * a[1] + 2 * b[0] * b[1] + a[0] * b[1] + b[0] * a[1])) / 12;
    }
    return { n: Math.abs(n), cov: [uu / n - (u / n) ** 2, uv / n - (u * v) / n ** 2, vv / n - (v / n) ** 2] };
  }

  const ray = (cal, u, v) => [(u - cal.intr.cx) / cal.intr.f, (v - cal.intr.cy) / cal.intr.f, 1];
  // Camera-frame point -> table frame { x, z, h }, h = height above the table top.
  function toTable(cal, P) {
    const q = [P[0] - cal.t[0], P[1] - cal.t[1], P[2] - cal.t[2]];
    return { x: dot(cal.r1, q) / dot(cal.r1, cal.r1), z: dot(cal.r2, q) / dot(cal.r2, cal.r2), h: dot(cal.n, q) };
  }
  const atDepth = (cal, u, v, Z) => toTable(cal, ray(cal, u, v).map((c) => c * Z));
  const onPlane = (cal, u, v, h) => {
    const p = L().liftPixel(cal, u, v, h);
    return { x: p.x, z: p.z, h };
  };
  const depthOf = (cal, p) => cal.t[2] + p.x * cal.r1[2] + p.z * cal.r2[2] + p.h * cal.n[2];

  function hull(pts) {
    const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const half = (list) => list.reduce((out, q) => {
      while (out.length > 1 && (out.at(-1)[0] - out.at(-2)[0]) * (q[1] - out.at(-2)[1]) - (out.at(-1)[1] - out.at(-2)[1]) * (q[0] - out.at(-2)[0]) <= 0) out.pop();
      out.push(q);
      return out;
    }, []);
    return [...half(p).slice(0, -1), ...half(p.reverse()).slice(0, -1)];
  }
  const hullArea = (pts) => { const ring = hull(pts); return Math.abs(ring.reduce((a, q, i) => a + q[0] * ring[(i + 1) % ring.length][1] - ring[(i + 1) % ring.length][0] * q[1], 0)) / 2; };

  // ---- outline fit: where a cube of known size must be to explain the pixels ----
  // Fingers hide part of a held cube, so pixels are judged as region-based trackers do (Prisacariu & Reid 2012; Zhong et al.
  // 2020): cube colour outside the outline and table inside it are both wrong; skin inside it is merely a finger in front,
  // and colour on the cube's own zone may be paper or cube, so it says nothing.
  const FIT = { skin: 0.35, lean: 0.9, soft: 0.05, yaws: 3, step: 0.015, half: 70 }; // cost of a skin pixel; of tilting by 1 rad and tolerance, as shares of the outline's pixels
  const isSkin = (r, g, b) => { const max = Math.max(r, g, b), d = max - Math.min(r, g, b); if (max < 40 || d < 0.2 * max) return false; const h = L().hsv(r, g, b)[0]; return h < 38 || h > 345; };

  // Running row sums of (cube, table, skin) pixels around (u, v), so an outline is scored from its two edges per row.
  function rowSums(img, raw, cls, code, u, v) {
    const u0 = Math.max(0, Math.round(u) - FIT.half), v0 = Math.max(0, Math.round(v) - FIT.half), w = Math.min(img.w, Math.round(u) + FIT.half) - u0, h = Math.min(img.h, Math.round(v) + FIT.half) - v0;
    const sums = [0, 1, 2].map(() => new Float32Array((w + 1) * h)), d = img.data;
    let total = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (y + v0) * img.w + x + u0, k = y * (w + 1) + x, own = raw[i] === code;
      const kind = own ? (cls[i] === code ? 0 : -1) : isSkin(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]) ? 2 : 1;
      for (let j = 0; j < 3; j++) sums[j][k + 1] = sums[j][k] + (j === kind ? 1 : 0);
      if (kind === 0) total++;
    }
    return { u0, v0, w, h, sums, total };
  }

  function outlineCost(cal, area, { u, v, h, yaw, ta, tb }, edge) {
    const p = onPlane(cal, u, v, h), c = (Math.cos(yaw) * edge) / 2, s = (Math.sin(yaw) * edge) / 2, pts = [];
    for (const [a, b] of [[c - s, s + c], [-c - s, c - s], [s - c, -s - c], [c + s, s - c]]) for (const y of [-edge / 2, edge / 2]) pts.push(L().projectPoint(cal, p.x + a + ta * y, p.z + b + tb * y, h + y - ta * a - tb * b));
    const ring = hull(pts), at = (sum, y, x) => { const k = Math.min(area.w, Math.max(0, x)), i = Math.min(area.w - 1, Math.floor(k)), q = y * (area.w + 1) + i; return sum[q] + (k - i) * (sum[q + 1] - sum[q]); };
    const inside = [0, 0, 0], top = Math.max(0, Math.ceil(Math.min(...ring.map((q) => q[1])) - area.v0)), end = Math.min(area.h - 1, Math.floor(Math.max(...ring.map((q) => q[1])) - area.v0));
    for (let y = top; y <= end; y++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < ring.length; i++) {
        const a = ring[i], b = ring[(i + 1) % ring.length], t = (y + area.v0 - a[1]) / (b[1] - a[1]);
        if (!(t >= 0 && t <= 1)) continue;
        const x = a[0] + t * (b[0] - a[0]) - area.u0 + 0.5;
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
      if (hi > lo) for (let j = 0; j < 3; j++) inside[j] += at(area.sums[j], y, hi) - at(area.sums[j], y, lo);
    }
    return area.total - inside[0] + inside[1] + FIT.skin * inside[2] + area.lean * (ta * ta + tb * tb);
  }

  // Best (u, v, yaw, tilt) for one height, walking downhill from a start.
  function settleOutline(cal, area, h, from, edge) {
    let best = { ta: 0, tb: 0, ...from, h };
    best.cost = outlineCost(cal, area, best, edge);
    for (const [d, turn] of [[3, 0.26], [1, 0.13], [0.5, 0]]) for (let again = 0, better = true; better && again < 8; again++) {
      better = false;
      for (const [key, by] of [['u', d], ['v', d], ...(turn ? [['yaw', turn], ['ta', turn / 2], ['tb', turn / 2]] : [])]) for (const sign of [1, -1]) {
        const q = { ...best, [key]: best[key] + sign * by }, cost = outlineCost(cal, area, q, edge);
        if (cost < best.cost - 1e-6) { best = { ...q, cost }; better = true; }
      }
    }
    return best;
  }
  // Pixels a box of edge s and height tall covers when it stands at p.
  function boxPixels(cal, p, s, tall, base = 0) {
    const pts = [];
    for (const dx of [-s / 2, s / 2]) for (const dz of [-s / 2, s / 2]) for (const h of tall ? [base, base + tall] : [base]) pts.push(L().projectPoint(cal, p.x + dx, p.z + dz, h));
    return hullArea(pts);
  }

  // Hand depth from the typical lengths of ten palm and finger segments (m). Pointing toward the camera only makes a
  // segment look shorter, so the 90th percentile of pixels per metre is taken: the segments seen from the side.
  // The lengths are a typical adult's; a held cube or the table corrects them for the hand in view.
  const SEGMENTS = [[0, 5, 0.095], [0, 9, 0.095], [0, 13, 0.09], [0, 17, 0.085], [5, 17, 0.063], [1, 5, 0.065], [5, 6, 0.043], [9, 10, 0.047], [13, 14, 0.043], [17, 18, 0.034]];
  const PALM = [0, 5, 9, 13, 17];
  function readHand(cal, { landmarks, world }) {
    const px = landmarks.map(([u, v]) => [u * cal.w, v * cal.h]);
    const perMetre = SEGMENTS.map(([a, b, m]) => Math.hypot(px[a][0] - px[b][0], px[a][1] - px[b][1]) / m).sort((x, y) => x - y)[8];
    const palmZ = PALM.reduce((a, i) => a + world[i][2], 0) / PALM.length, tips = [4, 8, 12];
    const palm = Math.max(1, Math.hypot(px[0][0] - px[9][0], px[0][1] - px[9][1])), grip = [mean3(tips.map((i) => px[i]), 0), mean3(tips.map((i) => px[i]), 1)];
    return perMetre > 1 ? { px, world, palmZ, grip, palm, raw: cal.intr.f / perMetre, tipZ: tips.reduce((a, i) => a + world[i][2], 0) / 3 - palmZ } : null;
  }
  const mean3 = (t, k) => (t[0][k] + t[1][k] + t[2][k]) / 3;

  // Every height gets its best outline; how sharply the cost rises around the lowest one tells how sure the height is.
  function profileHeights(cal, area, from, edge, lo, hi) {
    let at = null, list = [];
    for (let i = 0; i < FIT.yaws; i++) { const q = settleOutline(cal, area, from.h, { ...from, yaw: from.yaw + (i * Math.PI) / 2 / FIT.yaws }, edge); if (!at || q.cost < at.cost) at = q; }
    const walk = (dir) => { for (let q = at, h = at.h + dir * FIT.step; h > lo - 1e-9 && h < hi + 1e-9; h += dir * FIT.step) list.push((q = settleOutline(cal, area, h, q, edge))); };
    list.push(at);
    walk(1);
    walk(-1);
    const best = list.reduce((a, q) => (q.cost < a.cost ? q : a)), soft = Math.max(2, FIT.soft * boxPixels(cal, { ...onPlane(cal, best.u, best.v, best.h), h: best.h }, edge, edge, best.h - edge / 2));
    let sw = 0, m = 0, m2 = 0;
    for (const q of list) { const w = Math.exp((best.cost - q.cost) / soft); sw += w; m += w * q.h; m2 += w * q.h * q.h; }
    const h = m / sw;
    return { h, sd: Math.sqrt(Math.max(0, m2 / sw - h * h)), cost: best.cost, soft, near: (x) => list.reduce((a, q) => (Math.abs(q.h - x) < Math.abs(a.h - x) ? q : a)) };
  }

  // ---- joint filter for one held cube ----
  // State: height, its speed, and two scale errors (logs): of the cube's apparent size and of the hand's. Each error is
  // nearly constant during one carry and much larger than the frame-to-frame noise, so neither size gives a height by
  // itself. But every carry starts and ends on the table, where the height is known, and that is what reveals them.
  const NOISE = { accel: 10, speed: 1, cube: 0.03, hand: 0.08, cubeScale: 0.04, handScale: 0.1, drift: 0.05, rest: 0.004, sink: 0.02 }; // m/s^2; logs; per root second; m
  const startState = (h, hand = 0) => ({ x: [h, 0, 0, hand], P: [NOISE.rest, NOISE.speed, NOISE.cubeScale, NOISE.handScale].map((sd, i) => [0, 1, 2, 3].map((j) => (i === j ? sd * sd : 0))) });
  function predict({ x, P }, dt) {
    const q = NOISE.accel ** 2, d = NOISE.drift ** 2 * dt, F = (row) => [row[0] + dt * row[1], row[1], row[2], row[3]];
    const half = P.map(F), next = [0, 1, 2, 3].map((i) => half.map((r) => r[i])).map(F); // F P F^T, P symmetric
    next[0][0] += (q * dt ** 4) / 4; next[0][1] += (q * dt ** 3) / 2; next[1][0] += (q * dt ** 3) / 2; next[1][1] += q * dt * dt; next[2][2] += d; next[3][3] += d;
    return { x: F(x), P: next };
  }
  function correct({ x, P }, H, miss, sd) { // one number, `miss` = measured minus expected
    const ph = P.map((r) => r.reduce((a, v, i) => a + v * H[i], 0)), s = ph.reduce((a, v, i) => a + v * H[i], 0) + sd * sd;
    return { x: x.map((v, i) => v + (ph[i] / s) * miss), P: P.map((r, i) => r.map((v, j) => v - (ph[i] * ph[j]) / s)) };
  }
  // m: { u, v, cube, cubeSd, hand, rest }: depths by apparent size (m), whichever were measured; rest = known to lie on the table, with this sd.
  function update(cal, k, m, rest) {
    const slope = () => { const at = (h) => Math.log(depthOf(cal, onPlane(cal, m.u, m.v, h))), y = at(k.x[0]); return [y, (at(k.x[0] + 1e-3) - y) / 1e-3]; };
    if (m.rest) k = correct(k, [1, 0, 0, 0], (m.at ?? rest) - k.x[0], m.rest);
    if (m.cube) { const [y, d] = slope(); k = correct(k, [d, 0, 1, 0], Math.log(m.cube) - y - k.x[2], Math.hypot(NOISE.cube, m.cubeSd)); }
    if (m.hand) { const [y, d] = slope(); k = correct(k, [d, 0, 0, 1], Math.log(m.hand) - y - k.x[3], NOISE.hand); }
    return k;
  }
  // The whole carry at once (Rauch-Tung-Striebel): every height also uses what was seen later, the landing above all.
  function smoothCarry(cal, frames, rest, hand) {
    const kept = [];
    let k = startState(rest, hand);
    frames.forEach((m, i) => {
      const before = i ? predict(k, m.t - frames[i - 1].t) : k;
      kept.push({ before, after: (k = update(cal, before, m, rest)) });
    });
    for (let i = frames.length - 2; i >= 0; i--) {
      const { after } = kept[i], next = kept[i + 1], dt = frames[i + 1].t - frames[i].t, late = next.late || next.after;
      const w = L().solve(next.before.P.map((r) => r.slice()), late.x.map((v, j) => v - next.before.x[j])); // P^-1 (smoothed - predicted)
      if (w) { const g = [w[0], w[1] + dt * w[0], w[2], w[3]]; kept[i].late = { x: after.x.map((v, a) => v + after.P[a].reduce((q, p, b) => q + p * g[b], 0)) }; } // F^T w
    }
    return kept.map(({ after, late }) => (late || after).x);
  }

  const HANDS = { still: 0.02, stillS: 0.5, lie: 0.005 }; // share of the longer image side; s; m above the table
  // ---- the whole picture changing at once ----
  // Needs no zones. Small blocks of a coarse grey picture are compared with the same blocks JUMP.lag seconds earlier by
  // correlation, so a change of brightness does not count. A person moving changes some blocks; a jolted camera nearly all.
  const JUMP = { side: 64, block: 4, texture: 36, alike: 0.5, share: 0.8, blocks: 20, lag: 0.33, hits: 3 }; // in the team's clips: up to 0.60 with a steady camera, 0.97 when the phone was picked up
  function greyCells({ w, h, data }) {
    const g = Math.max(1, Math.round(Math.max(w, h) / JUMP.side)), gw = Math.floor(w / g), gh = Math.floor(h / g), out = new Float32Array(gw * gh);
    for (let y = 0; y < gh * g; y++) for (let x = 0; x < gw * g; x++) {
      const i = (y * w + x) * 4;
      out[Math.floor(y / g) * gw + Math.floor(x / g)] += (data[i] + 2 * data[i + 1] + data[i + 2]) / (4 * g * g);
    }
    return { gw, gh, out };
  }
  function changedShare(a, b) {
    const B = JUMP.block, N = B * B;
    let changed = 0, n = 0;
    for (let y = 0; y + B <= a.gh; y += B) for (let x = 0; x + B <= a.gw; x += B) {
      let sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
      for (let i = 0; i < N; i++) { const k = (y + Math.floor(i / B)) * a.gw + x + (i % B), p = a.out[k], q = b.out[k]; sa += p; sb += q; aa += p * p; bb += q * q; ab += p * q; }
      const va = aa / N - (sa / N) ** 2, vb = bb / N - (sb / N) ** 2;
      if (va < JUMP.texture) continue; // a blank wall says nothing
      n++;
      if ((ab / N - (sa * sb) / N / N) / Math.sqrt(va * Math.max(1, vb)) < JUMP.alike) changed++;
    }
    return n < JUMP.blocks ? 0 : changed / n;
  }

  // The camera that took the video, as column-major 4 x 4 matrices for WebGL: table frame (x, height, z) -> view -> clip.
  // Pixel numbers mean pixel centres, hence the halves.
  function viewMatrices(cal, near = 0.05, far = 30) {
    const { f, cx, cy } = cal.intr, { r1, r2, n, t, w, h } = cal, k = far - near;
    return {
      view: [...[r1, n, r2].flatMap((a) => [a[0], -a[1], -a[2], 0]), t[0], -t[1], -t[2], 1],
      projection: [(2 * f) / w, 0, 0, 0, 0, (2 * f) / h, 0, 0, 1 - (2 * (cx + 0.5)) / w, (2 * (cy + 0.5)) / h - 1, -(far + near) / k, -1, 0, 0, (-2 * far * near) / k, 0],
    };
  }

  // Camera centre in the table frame.
  const eyeOf = (cal) => toTable(cal, [0, 0, 0]);

  // A cube looks the same every quarter turn, so yaws are averaged as angles of four times the size.
  const turnMean = (list) => list.length && Math.atan2(list.reduce((a, y) => a + Math.sin(4 * y), 0), list.reduce((a, y) => a + Math.cos(4 * y), 0)) / 4;
  const steadyYaw = (frames) => turnMean(frames.map((m) => m.yaw).filter((y) => y !== undefined));

  // One frame misjudges a hand's distance by about 5%. In a recording the distance is averaged over the frames around it;
  // only the distance, so every joint stays on its own pixel.
  const STEADY = 4, dist = (p, e) => Math.hypot(p.x - e.x, p.z - e.z, p.h - e.h);
  function steadyHands(states, eye) {
    const reach = (hand) => dist(hand[9], eye), way = (hand) => ['x', 'z', 'h'].map((k) => (hand[9][k] - eye[k]) / reach(hand));
    return states.map((s, i) => ({ ...s, hands: s.hands.map((hand) => {
      const w = way(hand), same = [reach(hand)];
      for (const dir of [-1, 1]) for (let j = i + dir, last = w; Math.abs(j - i) <= STEADY && states[j]; j += dir) {
        const next = states[j].hands.map((q) => ({ q, d: Math.acos(Math.min(1, dot(way(q), last))) })).filter((x) => x.d < 0.08).sort((a, b) => a.d - b.d)[0];
        if (!next) break;
        same.push(reach(next.q));
        last = way(next.q);
      }
      const by = med(same) / reach(hand);
      return hand.map((p) => ({ x: eye.x + by * (p.x - eye.x), z: eye.z + by * (p.z - eye.z), h: eye.h + by * (p.h - eye.h) }));
    }) }));
  }

  function createTracker(calibration, options = {}) {
    const cal = { ...calibration, intr: { ...calibration.intr } };
    let centre = [cal.intr.cx, cal.intr.cy];
    const o = { ...DEFAULTS, ...options }, n = cal.w * cal.h, rest = o.cube / 2;
    let includeFourthCube = o.includeFourthCube === true;
    const trackedColors = () => includeFourthCube ? [...COLORS, FOURTH_COLOR] : COLORS;
    const watched = new Uint8Array(n);
    const watch = () => {
      for (let i = 0; i < n; i++) {
        const u = i % cal.w, v = (i - u) / cal.w;
        watched[i] = [0, 0.15, 0.3].some((h) => { const p = onPlane(cal, u, v, h); return Math.abs(p.x) < o.reach && Math.abs(p.z) < o.reach; }) ? 1 : 0;
      }
    };
    watch();
    const zones = {}, seen = {}, cubes = {}, events = [], marks = {}, early = [];
    let handScale = 0, count = -1, shift = [0, 0], cameraMoved = false, jumps = 0, refined = false, before = null, dt = 0;
    const log = (t, type, color, p, extra) => events.push({ t: +t.toFixed(3), type, color, x: +p.x.toFixed(4), z: +p.z.toFixed(4), ...extra });

    const fit = (b, edge, tall) => Math.abs(Math.log(b.n / Math.max(1, boxPixels(cal, onPlane(cal, b.u, b.v, tall / 2), edge, tall))));

    // A zone is flat and larger than a cube; it is accepted after it stays put for ZONE_HITS frames.
    function findZone(color, list) {
      const best = list.map((b) => ({ b, e: fit(b, o.zone, 0) })).filter(({ b, e }) => e < 0.4 && e < fit(b, o.cube, o.cube)).sort((a, b) => a.e - b.e)[0];
      if (!best) return;
      const p = onPlane(cal, best.b.u, best.b.v, 0), s = (seen[color] = seen[color] && dxz(seen[color].at(-1), p) < 0.02 ? [...seen[color], p] : [p]);
      if (s.length < ZONE_HITS) return;
      zones[color] = { x: med(s.map((q) => q.x)), z: med(s.map((q) => q.z)) };
      marks[color] = { u: best.b.u - shift[0], v: best.b.v - shift[1], n: best.b.n, cov: best.b.cov };
    }

    // Once, before anything has been picked up: use the zones' shapes to correct the clicked corners, then start afresh.
    function refineOnZones() {
      if (refined || Object.keys(marks).length < 3 || events.length) return;
      refined = true;
      const better = adjust([{ ...cal, intr: { ...cal.intr, cx: centre[0], cy: centre[1] } }], { ...cal.facts, squares: Object.values(marks), zone: o.zone });
      if (!better) return;
      Object.assign(cal, better, { intr: { ...better.intr } });
      centre = [cal.intr.cx, cal.intr.cy];
      shift = [0, 0];
      for (const [color, m] of Object.entries(marks)) { const p = onPlane(cal, m.u, m.v, 0); zones[color] = { x: p.x, z: p.z }; }
      for (const color of Object.keys(cubes)) delete cubes[color];
      watch();
    }

    // A sudden move: two zones of different colours turn up displaced by the same large step, several frames running.
    function jumped(all) {
      const d = Object.entries(marks).flatMap(([color, m]) => all.filter((b) => b.cls === CODE[color] && Math.abs(Math.log(b.n / m.n)) < 0.3).map((b) => ({ color, u: b.u - m.u, v: b.v - m.v })));
      const agree = d.some((a, i) => Math.hypot(a.u, a.v) > MAX_SHIFT * Math.max(cal.w, cal.h) && d.slice(i + 1).some((b) => b.color !== a.color && Math.hypot(a.u - b.u, a.v - b.v) < 0.02 * cal.w));
      jumps = agree ? jumps + 1 : 0;
      return jumps >= 5;
    }

    let greys = [], jolts = 0;
    function jolted(img, t) {
      greys = [...greys, { t, g: greyCells(img) }].filter((x) => t - x.t < 2 * JUMP.lag);
      const old = greys.filter((x) => t - x.t >= JUMP.lag).at(-1);
      jolts = old && changedShare(old.g, greys.at(-1).g) > JUMP.share ? jolts + 1 : 0;
      return jolts >= JUMP.hits;
    }

    // Only zones seen whole count: a cube or hand over one would pull its centre.
    function followCamera(all) {
      const moves = Object.entries(marks).map(([color, m]) => {
        const b = all.filter((x) => x.cls === CODE[color] && Math.abs(x.n / m.n - 1) < 0.08).sort((x, y) => Math.hypot(x.u - m.u - shift[0], x.v - m.v - shift[1]) - Math.hypot(y.u - m.u - shift[0], y.v - m.v - shift[1]))[0];
        return b && [b.u - m.u, b.v - m.v];
      }).filter((d) => d && Math.hypot(d[0] - shift[0], d[1] - shift[1]) < 0.05 * cal.w);
      cameraMoved = cameraMoved || jumped(all);
      if (!moves.length) return;
      shift = [0, 1].map((k) => shift[k] + 0.5 * (moves.reduce((a, d) => a + d[k], 0) / moves.length - shift[k]));
      cameraMoved = cameraMoved || Math.hypot(...shift) > MAX_SHIFT * Math.max(cal.w, cal.h);
      [cal.intr.cx, cal.intr.cy] = [centre[0] + shift[0], centre[1] + shift[1]];
    }

    // How a paper lies: the turn at which its square holds the most pixels of its colour. Only for drawing.
    function zoneYaw(cls, color, { x, z }) {
      let best = { yaw: 0, n: -1 };
      for (let i = 0; i < 18; i++) {
        const yaw = ((i - 9) * Math.PI) / 36, c = Math.cos(yaw), s = Math.sin(yaw);
        let n = 0;
        for (let a = -7; a <= 7; a++) for (let b = -7; b <= 7; b++) {
          const p = (a / 14.5) * o.zone, q = (b / 14.5) * o.zone, [u, v] = L().projectPoint(cal, x + p * c - q * s, z + p * s + q * c, 0).map(Math.round);
          if (u >= 0 && v >= 0 && u < cal.w && v < cal.h && cls[v * cal.w + u] === CODE[color]) n++;
        }
        if (n > best.n || (n === best.n && Math.abs(yaw) < Math.abs(best.yaw))) best = { yaw, n };
      }
      return best.yaw;
    }

    // Pixels of a found zone are ignored for its own colour, so only a cube standing on or above it is left.
    function hideZones(cls) {
      const half = o.zone / 2 + 0.012;
      for (const [color, z] of Object.entries(zones)) {
        const r = Math.hypot(half, half), pts = [[-r, -r], [r, -r], [r, r], [-r, r]].map(([a, b]) => L().projectPoint(cal, z.x + a, z.z + b, 0));
        const lo = (k, max) => Math.max(0, Math.floor(Math.min(...pts.map((p) => p[k])))), hi = (k, max) => Math.min(max - 1, Math.ceil(Math.max(...pts.map((p) => p[k]))));
        for (let v = lo(1); v <= hi(1, cal.h); v++) for (let u = lo(0); u <= hi(0, cal.w); u++) {
          const i = v * cal.w + u;
          if (cls[i] !== CODE[color]) continue;
          if (dxz(onPlane(cal, u, v, 0), z) < half * 1.2) cls[i] = 0;
        }
      }
    }

    const handAt = (hands, u, v) => hands.map((h) => ({ h, d: Math.min(...h.px.map((p) => Math.hypot(p[0] - u, p[1] - v))) / h.palm })).filter((x) => x.d < HAND_GAP).sort((a, b) => a.d - b.d)[0]?.h;

    let view = null; // this frame: { img, raw, cls }, raw = colours before the zones were hidden
    const areaAt = (color, u, v) => ({ ...rowSums(view.img, view.raw, view.cls, CODE[color], u, v), lean: FIT.lean * boxPixels(cal, onPlane(cal, u, v, rest), o.cube, o.cube) });

    // At rest the height is known, so the outline gives the cube's edge as this camera and colour show it.
    function edgeAtRest(c, color, b) {
      const area = areaAt(color, b.u, b.v);
      const at = (e, yaw) => ({ ...settleOutline(cal, area, rest, { u: b.u, v: b.v, yaw }, e), e }), better = (a, q) => (q.cost < a.cost ? q : a);
      let best = (c.edges.length ? [0] : [0, 1, 2]).map((i) => at(c.edge, c.yaw + (i * Math.PI) / 6)).reduce(better);
      for (const d of [0.02 * o.cube, -0.02 * o.cube]) for (let q = at(best.e + d, best.yaw); q.cost < best.cost && q.e > 0.75 * o.cube && q.e < 1.3 * o.cube; q = at(best.e + d, best.yaw)) best = q;
      c.yaw = best.yaw;
      return best.e;
    }

    const toward = (p, z, by) => (by ? { ...p, x: p.x + by * (z.x - p.x), z: p.z + by * (z.z - p.z) } : p);
    // Where a cube of this height would seem to be if its apparent size were taken at face value.
    function apparent(c, u, v) {
      const [h, , off] = c.k.x, y = (x) => Math.log(depthOf(cal, onPlane(cal, u, v, x)));
      return h + off / ((y(h + 1e-3) - y(h)) / 1e-3);
    }
    const settled = (u, v) => ({ u: u - shift[0], v: v - shift[1] }); // pixels with the camera's drift taken out, for finish()
    const see = (c, m, t) => { c.k = update(cal, predict(c.k, clamp(t - c.tick, [1e-3, 0.5])), m, rest); c.k.x[0] = clamp(c.k.x[0], [rest, MAX_CARRY]); c.frames.push({ i: count, t, ...m, ...settled(m.u, m.v) }); };

    function carried(c, color, b, hand, t) {
      const area = areaAt(color, b.u, b.v), k = predict(c.k, clamp(t - c.tick, [1e-3, 0.5])), seem = apparent({ k }, b.u, b.v);
      const from = { u: b.u, v: b.v, h: clamp(seem, [rest, MAX_CARRY]), yaw: c.yaw }, reach = 0.08 + 2 * Math.sqrt(k.P[0][0]);
      const fit3 = profileHeights(cal, area, from, c.edge, Math.max(rest, from.h - reach), Math.min(MAX_CARRY, from.h + reach));
      const depth = (h) => depthOf(cal, onPlane(cal, b.u, b.v, h)), at = depth(fit3.h);
      see(c, { u: b.u, v: b.v, cube: at, cubeSd: Math.abs(Math.log(depth(fit3.h + 1e-3) / at)) * 1e3 * fit3.sd, hand: hand && hand.raw + hand.tipZ }, t);
      const q = fit3.near(apparent(c, b.u, b.v));
      c.yaw = q.yaw;
      Object.assign(c.frames.at(-1), { ...settled(q.u, q.v), yaw: q.yaw });
      return { ...onPlane(cal, q.u, q.v, c.k.x[0]), sd: Math.sqrt(c.k.P[0][0]), source: 'size', q };
    }

    // In the hand but out of sight: it moves with the fingers. At its own zone (where paper and cube share a colour) it
    // is being put down, so it sinks onto the zone instead of hanging where it was last seen.
    const overZone = (c, color) => zones[color] && [rest, c.k.x[0]].some((h) => dxz(onPlane(cal, ...c.uv, h), zones[color]) < o.zone);
    function followHidden(c, color, hands, t) {
      const hand = handAt(hands, ...c.uv), z = zones[color], was = c.k.x[0];
      const down = overZone(c, color); // the hand may leave now; the cube stays
      if (hand && c.grab && !down) c.uv = [hand.grip[0] + c.grab[0], hand.grip[1] + c.grab[1]];
      see(c, { u: c.uv[0], v: c.uv[1], hidden: true, hand: hand && c.grab && hand.raw + hand.tipZ }, t);
      const ease = down ? 1 - Math.exp(-dt / SINK_S) : 0;
      if (down) { c.k.x[0] = Math.min(c.k.x[0], hand ? was : was + ease * (rest - was)); c.k.x[1] = Math.min(0, c.k.x[1]); }
      c.sunk = down ? (c.sunk || 0) + dt : 0;
      const m = c.frames.at(-1), onto = 1 - Math.exp(-c.sunk / SINK_S);
      if (down) Object.assign(m, { at: c.k.x[0], rest: NOISE.sink, onto, zone: z }); // for finish(): it was going down here
      c.tick = t;
      const surface = onPlane(cal, ...c.uv, c.k.x[0]);
      const p = z ? toward(surface, z, onto) : surface;
      c.pos = { ...(within(p) ? p : c.pos), source: 'held' }; // outside the watched area: not believed, the last place stays
    }

    // The last carry is over: it ended on the table, at p.
    function land(c, p, basis, t) {
      if (!c.frames.length) return;
      for (const m of c.frames) if (basis === 'seen' && t - m.t < STILL_S) Object.assign(m, { at: rest, rest: NOISE.rest });
      const [u, v] = L().projectPoint(cal, p.x, p.z, rest);
      c.frames.push({ i: count, t: t + 1e-3, ...settled(u, v), rest: basis === 'seen' ? NOISE.rest : 0.01, end: true });
      c.runs.push(c.frames);
      c.frames = [];
      if (c.k.x[3]) handScale = 0.5 * (handScale + c.k.x[3]);
    }

    const within = (p) => Math.abs(p.x) <= o.reach && Math.abs(p.z) <= o.reach;
    const inZone = (color, p) => zones[color] && dxz(p, zones[color]) < o.zone / 2 + 0.03;

    // basis: how the end of a move is known. Seen lying still, or only that the cube vanished over its own zone.
    function settle(c, color, t, p, basis) {
      const placed = inZone(color, p), inferred = basis === 'not seen' || basis === 'found elsewhere';
      log(t, placed ? 'place' : 'put down', color, p, { basis, ...(inferred && { inferred }), ...(placed && { position: 'zone centre' }) });
      if (basis === 'not seen') c.guess = { home: c.home, events: events.slice(c.state === 'rest' ? -2 : -1), hits: 0 }; // a real pick is not part of the guess
      if (c.state === 'carried') land(c, p, basis, t);
      Object.assign(c, { near: [], state: placed ? 'placed' : 'rest', home: p, pos: { ...p, h: rest }, moved: 0, samples: [p], stale: false, uv: L().projectPoint(cal, p.x, p.z, rest), landed: basis, found: null });
    }

    // A placement nobody saw can be wrong. A cube of that colour and size lying still elsewhere for FOUND_S, not where
    // another cube is known to be (in shadow one colour can look like another), is that cube.
    function foundElsewhere(c, color, list, t) {
      if (c.state !== 'placed' || c.landed === 'seen') return false;
      const taken = (p) => Object.entries(cubes).some(([k, x]) => k !== color && dxz(x.home, p) < o.cube);
      const p = list.filter((x) => fit(x, o.cube, o.cube) < AREA_TOL).map((x) => onPlane(cal, x.u, x.v, rest)).find((q) => within(q) && !inZone(color, q) && !taken(q));
      c.found = p && c.found && dxz(p, c.found.p) < STILL ? { p: c.found.p, s: c.found.s + dt } : p ? { p, s: 0 } : null;
      if (!c.found || c.found.s < FOUND_S) return false;
      settle(c, color, t, c.found.p, 'found elsewhere');
      return true;
    }

    function stepCube(color, list, hands, t) {
      const c = cubes[color];
      const near = (b) => (c ? Math.hypot(b.u - c.uv[0], b.v - c.uv[1]) : 0);
      const share = (x) => x.n / boxPixels(cal, onPlane(cal, x.u, x.v, rest), o.cube, o.cube);
      const b = list.filter((x) => x.n >= 8 && share(x) > (c?.state === 'carried' ? 0.15 : 0.3) && share(x) < 4)
        .filter((x) => { // a placed cube can only leave from its zone: not the zone's own edges, nor a look-alike elsewhere
          const p = onPlane(cal, x.u, x.v, rest);
          return c?.state !== 'placed' || c.moved || (!inZone(color, p) && dxz(p, zones[color]) < 1.5 * o.zone);
        })
        .filter((x) => c || fit(x, o.cube, o.cube) < AREA_TOL)
        .sort((x, y) => (c ? near(x) - near(y) : fit(x, o.cube, o.cube) - fit(y, o.cube, o.cube)))[0];
      if (!c) {
        const p = b && onPlane(cal, b.u, b.v, rest);
        if (!b || !within(p)) return;
        cubes[color] = { state: 'rest', home: p, pos: p, uv: [b.u, b.v], samples: [p], moved: 0, edges: [], edge: o.cube, yaw: 0, k: startState(rest), tick: t, track: [], near: [], frames: [], runs: [], lastSeen: t, unseen: 0, guess: null, window: [] };
        return;
      }
      if (c.guess && c.state === 'placed') {
        const back = list.find((x) => fit(x, o.cube, o.cube) < AREA_TOL && dxz(onPlane(cal, x.u, x.v, rest), c.guess.home) < MOVED);
        c.guess.hits = back ? c.guess.hits + 1 : 0;
        if (c.guess.hits >= BACK_HITS) { // it never left: something had only covered it
          for (const e of c.guess.events) if (events.includes(e)) events.splice(events.indexOf(e), 1);
          Object.assign(c, { state: 'rest', home: c.guess.home, pos: c.guess.home, samples: [c.guess.home], uv: [back.u, back.v], moved: 0, unseen: 0, lastSeen: t, tick: t, stale: false, guess: null });
          return;
        }
      }
      if (foundElsewhere(c, color, list, t)) return;
      if (!b) {
        c.stale = true;
        c.unseen += dt;
        if (c.state === 'carried') followHidden(c, color, hands, t);
        if (!zones[color] || c.state === 'placed') return;
        const atZone = c.state === 'carried' && overZone(c, color), hand = handAt(hands, ...c.uv);
        if (hand && !(atZone && c.unseen > GONE_S)) return;
        if (c.unseen > (atZone ? STILL_S : GONE_S)) {
          if (c.state === 'rest') log(c.lastSeen, 'grasp', color, c.home, { basis: 'not seen', inferred: true });
          settle(c, color, t, { ...zones[color], h: rest }, atZone ? 'vanished at its zone' : 'not seen');
        }
        return;
      }
      const flat = onPlane(cal, b.u, b.v, rest), hand = handAt(hands, b.u, b.v);
      Object.assign(c, { uv: [b.u, b.v], lastSeen: t, unseen: 0, sunk: 0, stale: false });
      if (c.state !== 'carried') {
        const away = dxz(flat, c.home);
        c.moved = away > MOVED && (hand || c.moved || away > 2 * MOVED) ? c.moved + 1 : 0;
        if (!c.moved && !hand && c.state === 'rest') { // still and unobstructed: refine the resting place
          c.samples = [...c.samples, flat].slice(-15);
          c.home = { x: med(c.samples.map((p) => p.x)), z: med(c.samples.map((p) => p.z)), h: rest };
          c.pos = c.home;
          if (c.edges.length < 15) { c.edges = [...c.edges, edgeAtRest(c, color, b)]; c.edge = med(c.edges); }
          c.tick = t;
        }
        // fingers closing on a cube that still lies there: the height is known, so this measures the hand
        if (hand && c.state === 'rest' && dxz(flat, c.home) < STILL) c.near = [...c.near, { i: count, t, u: b.u, v: b.v, hand: hand.raw + hand.tipZ, rest: NOISE.rest }].filter((m) => t - m.t < 1);
        if (c.moved < LIFT_HITS) return;
        if (!Object.keys(zones).length) { // nothing fixed to judge by yet, so nothing is logged: it may be the camera that moved
          early.push(t);
          return void delete cubes[color];
        }
        log(t, 'grasp', color, c.home);
        Object.assign(c, { state: 'carried', guess: null, window: [], k: startState(rest, handScale), frames: [], tick: c.near[0]?.t ?? c.tick });
        for (const m of c.near) { see(c, m, m.t); c.tick = m.t; }
      }
      c.window = [...c.window, { t, flat }].filter((w) => t - w.t <= STILL_S + 0.1);
      const still = t - c.window[0].t >= STILL_S && c.window.every((w) => dxz(w.flat, flat) < STILL);
      if (still && !hand) return settle(c, color, t, inZone(color, flat) ? { ...zones[color], h: rest } : flat, 'seen');
      const { q, ...pos } = carried(c, color, b, hand, t);
      if (!within(pos)) return void (c.stale = true); // outside the watched area: not believed, the last place stays
      c.pos = pos;
      if (hand) [hand.k, hand.color] = [clamp(depthOf(cal, c.pos) / (hand.raw + hand.tipZ), SCALE), color]; // these fingers are on this cube
      c.tick = t;
      c.grab = hand ? [b.u - hand.grip[0], b.v - hand.grip[1]] : null;
      c.track.push({ t, u: q.u - shift[0], v: q.v - shift[1], ...c.pos });
    }

    // img: { w, h, data } RGBA at the calibrated size. rawHands: [{ landmarks: [[u, v]] in 0..1, world: [[x, y, z]] m }].
    function step(img, rawHands, t) {
      dt = before === null ? 0 : Math.min(MAX_DT, Math.max(0, t - before));
      before = t;
      count++;
      const cls = L().classMap(img, classify);
      for (let i = 0; i < n; i++) if (!watched[i]) cls[i] = 0;
      const first = COLORS.filter((c) => !zones[c]);
      const all = L().blobs(img, cls);
      followCamera(all);
      cameraMoved = cameraMoved || jolted(img, t);
      if (cameraMoved) return state([], t); // positions would be wrong: stop until the corners are clicked again
      if (first.length) {
        for (const c of first) findZone(c, all.filter((b) => b.cls === CODE[c]));
        refineOnZones();
        for (const [c, z] of Object.entries(zones)) if (z.yaw === undefined) z.yaw = zoneYaw(cls, c, z);
      }
      view = { img, raw: cls.slice(), cls };
      hideZones(cls);
      const found = L().blobs(img, cls), hands = rawHands.map((h) => readHand(cal, h)).filter(Boolean);
      // until a colour's zone is known, its biggest blob may be the zone: cubes wait for zones, or for a clear size match
      for (const c of trackedColors()) stepCube(c, found.filter((b) => b.cls === CODE[c] && (zones[c] || fit(b, o.cube, o.cube) < fit(b, o.zone, 0))), hands, t);
      const lifted = [...early, ...events.filter((e) => e.type === 'grasp' && !e.inferred).map((e) => e.t)];
      if (lifted.filter((at) => t - at < 0.3).length > 2) cameraMoved = true; // two hands cannot: the view itself moved
      return state(hands, t);
    }

    // A hand on a cube is as far away as the cube. Any other has the usual size, but cannot be inside the table, and lies
    // on it when it has not moved for HANDS.stillS: nobody holds a hand that still in the air.
    let parked = [];
    function placeHands(hands, t) {
      const joints = (h, k) => h.px.map((p, i) => atDepth(cal, p[0], p[1], (h.raw + h.world[i][2] - h.palmZ) * k));
      parked = hands.map((h) => {
        const at = [0, 1].map((k) => PALM.reduce((a, i) => a + h.px[i][k], 0) / PALM.length);
        return parked.find((f) => Math.hypot(f.at[0] - at[0], f.at[1] - at[1]) < HANDS.still * Math.max(cal.w, cal.h)) || { at, since: t };
      });
      return hands.map((h, j) => {
        let k = h.k || 1;
        const low = (q) => Math.min(...joints(h, q).map((p) => p.h));
        if (!h.k && (low(k) < HANDS.lie || t - parked[j].since > HANDS.stillS)) for (let i = 0; i < 4; i++) {
          const l = low(k), d = (low(k * 1.001) - l) / (k * 0.001);
          if (d < 0) k = clamp(k + (HANDS.lie - l) / d, SCALE);
        }
        return joints(h, k);
      });
    }

    function state(hands, t) {
      const active = trackedColors();
      const held = active.find((c) => cubes[c]?.state === 'carried');
      const reach = hands.length && active.some((c) => cubes[c]?.state === 'rest' && handAt(hands, ...cubes[c].uv));
      return {
        t, zones, events, shift, cameraMoved, phase: held ? (cubes[held].pos.h > rest + 0.03 ? 'transfer' : 'lift') : reach ? 'approach' : 'idle', held: held || null,
        cubes: Object.fromEntries(active.filter((k) => cubes[k]).map((k) => { const c = cubes[k]; return [k, { ...(k === FOURTH_COLOR ? { id: 'cube-04' } : {}), state: c.state, pos: c.pos, yaw: (c.state === 'carried' && steadyYaw(c.frames.slice(-5))) || c.yaw, uv: c.uv, stale: c.stale, source: c.state === 'carried' ? c.pos.source : 'table', target: k === FOURTH_COLOR ? null : (zones[k] || null), target_status: k === FOURTH_COLOR ? 'Detected — Target Unverified' : (zones[k] ? 'Target Verified' : 'Target Unavailable') }]; })),
        hands: placeHands(hands, t), holding: hands.map((h) => h.color || null),
      };
    }

    // The camera as it stood at an earlier state: it may have drifted since.
    const calAt = (s) => ({ ...cal, intr: { ...cal.intr, cx: centre[0] + s.shift[0], cy: centre[1] + s.shift[1] } });

    // After the last frame: every carry again, now knowing how it ended. states = what step() returned, all of them, in
    // order; the result is the same list with better heights, and each holding hand moved along with its cube.
    function finish(states) {
      const out = states.map((s) => ({ ...s, cubes: { ...s.cubes }, hands: s.hands.slice() })), eye = eyeOf(cal), still = calAt({ shift: [0, 0] });
      for (const [color, c] of Object.entries(cubes)) for (const frames of [...c.runs, c.frames]) {
        smoothCarry(still, frames, rest, handScale).forEach(([h], j) => {
          const m = frames[j], s = out[m.i], q = s?.cubes[color];
          if (m.end || q?.state !== 'carried') return;
          const p = toward(onPlane(still, m.u, m.v, clamp(h, [rest, MAX_CARRY])), m.zone, m.onto), pos = { ...q.pos, ...(within(p) && p) }, by = depthOf(cal, pos) / depthOf(cal, q.pos);
          s.cubes[color] = { ...q, pos, yaw: steadyYaw(frames.slice(Math.max(0, j - 4), j + 5)) || q.yaw };
          s.hands = s.hands.map((hand, i) => (s.holding[i] === color ? hand.map((p) => ({ x: eye.x + by * (p.x - eye.x), z: eye.z + by * (p.z - eye.z), h: eye.h + by * (p.h - eye.h) })) : hand));
        });
      }
      return steadyHands(out, eye);
    }

    return { step, finish, calAt, cal, zones, cubes, events,
      setIncludeFourthCube(enabled) { includeFourthCube = enabled === true; return includeFourthCube; },
      get includeFourthCube() { return includeFourthCube; } };
  }

  CR.live3d = { COLORS, FOURTH_COLOR, DEFAULTS, classify, focalFrom, calibrate, toTable, atDepth, onPlane, depthOf, eyeOf, viewMatrices, readHand, createTracker };
  if (typeof module !== 'undefined') module.exports = CR;
})();
