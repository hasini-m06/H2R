// Unitree G1 model checks: vendored URDF loads, stance stands on the floor, the sim's control
// abstraction matches G1 geometry, and the real 7-DoF arms reach every pick/place target.
const test = require('node:test');
const assert = require('node:assert/strict');
for (const f of ['world', 'robot', 'fake-groot']) require(`../web/core/${f}.js`);
require('../web/assets/g1/g1-model.js');
require('../web/core/g1.js');
const CR = globalThis.CR, G = CR.g1, W = CR.world;

test('G1 model: 58 link meshes incl. 5-finger Inspire hands, no vendor logo, feet on the floor', () => {
  const links = Object.values(CR.G1_MODEL.urdf.links).filter(Boolean);
  assert.equal(links.length, 58);
  for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky']) for (const P of ['L', 'R']) assert.ok(CR.G1_MODEL.urdf.links[`${P}_${f}_proximal`], `${P} ${f}`);
  assert.equal(CR.G1_MODEL.urdf.links.logo_link, null);
  const pelvisY = G.model().pelvisY;
  assert.ok(pelvisY > 0.7 && pelvisY < 0.8, `pelvis height ${pelvisY}`);
});

test('sim shoulders match the G1 shoulder joints within 1 mm, left arm at +x', () => {
  for (const arm of CR.robot.ARMS) {
    const g = G.shoulder(arm), s = CR.robot.SHOULDER[arm];
    assert.ok(Math.hypot(g.x - s.x, g.y - s.y, g.z - s.z) < 1e-3, arm);
  }
  assert.ok(CR.robot.SHOULDER.left.x > 0);
});

test('G1 arms put the Inspire-hand grasp point on every pick and place target within 3 mm', () => {
  const S = W.SPAWN, top = W.TABLE.top, cases = [];
  for (const arm of CR.robot.ARMS) for (const x of [S.minX, 0, S.maxX]) for (const z of [S.minZ, S.maxZ]) for (const y of [top + 0.025, CR.groot.H.hover]) cases.push([arm, { x, y, z }]);
  for (const x of W.BIN.xs) cases.push([x > 0.01 ? 'left' : 'right', { x, y: CR.groot.H.drop, z: W.BIN.z }]);
  for (const [arm, p] of cases) {
    const { err } = G.solveArm(arm, p, null, 80);
    assert.ok(err < 3e-3, `${arm} ${JSON.stringify(p)} err ${err}`);
  }
});

test('Inspire fingers curl with grip and coupled joints follow their mimic multipliers', () => {
  const open = G.handQ('left', 0), closed = G.handQ('left', 1);
  assert.equal(open.L_index_proximal_joint, 0);
  assert.ok(closed.L_index_proximal_joint > 0.9 && closed.L_pinky_proximal_joint > 0.9);
  const tip = (q) => { const T = G.fk({ ...G.stanceQ(), ...q }); return G.apply(T.L_index_intermediate, [0, 0, 0]); };
  const palm = (q) => G.apply(G.fk({ ...G.stanceQ(), ...q }).L_hand_base_link, [-0.05, -0.11, 0]);
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  assert.ok(d(tip(closed), palm(closed)) < d(tip(open), palm(open)), 'closing moves the fingertips toward the palm');
});

test('g1: an arm hint moves the whole arm (elbow out sideways) while the hand stays on target', () => {
  const G = globalThis.CR.g1, target = { x: 0.25, y: 0.95, z: 0.25 }, side = 'left';
  const elbowOf = (q) => { const t = G.fk({ ...G.stanceQ(), ...q })[`${side}_elbow_link`]; return { x: t[3], y: t[7], z: t[11] }; };
  const plain = G.solveArm(side, target, null, 80);
  const hinted = G.solveArm(side, target, null, 80, 2e-3, { upper: { x: 1, y: -0.3, z: 0.1 }, fore: { x: 0, y: -0.2, z: 1 } });
  assert.ok(hinted.err < 4e-3, `hand error ${hinted.err}`);
  assert.ok(elbowOf(hinted.q).x > elbowOf(plain.q).x + 0.05, 'elbow follows the operator out to the side');
});

// ---- motion: the arm the viewer draws (G.createArms) ----
for (const f of ['runner', 'teleop']) require(`../web/core/${f}.js`);
const TP = CR.teleop, R = CR.robot, DT = 1 / 30;
const pt = (T, l) => [T[l][3], T[l][7], T[l][11]];
const minus = (a, b) => a.map((v, k) => v - b[k]);
const degrees = (a, b) => (Math.acos(Math.min(1, a.reduce((s, v, k) => s + v * b[k], 0) / Math.hypot(...a) / Math.hypot(...b))) * 180) / Math.PI;
const rest = () => ({ left: R.fk('left', R.homeQ('left')).ee, right: R.fk('right', R.homeQ('right')).ee });
const handError = (side, q, ee) => { const g = G.graspPoint(side, G.fk({ ...G.stanceQ(), ...q })); return Math.hypot(g[0] - ee.x, g[1] - ee.y, g[2] - ee.z); };

// A tracked operator: upper arm and forearm directions (robot frame: x = person's left, y up, z forward).
function operator(upper, fore) {
  const w = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));
  for (const side of R.ARMS) {
    const s = side === 'left' ? 1 : -1, j = TP.POSE[side], unit = (v) => { const n = Math.hypot(...v); return [(s * v[0]) / n, v[1] / n, v[2] / n]; };
    const sh = [s * 0.18, 0.45, 0], el = unit(upper).map((v, k) => sh[k] + 0.28 * v), wr = unit(fore).map((v, k) => el[k] + 0.25 * v);
    for (const [i, p] of [[j.shoulder, sh], [j.elbow, el], [j.wrist, wr]]) w[i] = { x: p[0], y: -p[1], z: -p[2] };
  }
  const calib = TP.defaultCalib(), ee = {}, hints = {};
  for (const side of R.ARMS) { ee[side] = TP.retargetArm(w, calib, side); hints[side] = TP.armHint(w, side); }
  return { ee, hints };
}
// Hand targets travel as the sim hand does (never faster than 1.5 m/s here): the step list from `from` to `to`.
function travel(from, to) {
  const n = Math.max(1, Math.ceil(Math.max(...R.ARMS.map((s) => Math.hypot(to[s].x - from[s].x, to[s].y - from[s].y, to[s].z - from[s].z))) / (1.5 * DT)));
  return Array.from({ length: n }, (_, i) => Object.fromEntries(R.ARMS.map((s) => [s, Object.fromEntries(['x', 'y', 'z'].map((k) => [k, from[s][k] + ((to[s][k] - from[s][k]) * (i + 1)) / n]))])));
}
const POSES = [[[0.2, -1, 0.1], [0, -0.2, 1]], [[0.3, -0.3, 1], [0, 0.6, 0.6]], [[1, -0.4, 0.1], [0, 0.2, 1]], [[0.1, -1, 0.2], [-0.3, 0.8, 0.5]], [[0.3, -0.8, 0.5], [-0.8, 0.1, 0.6]], [[0.8, -0.2, 0.5], [0, 1, 0.1]]];
const settle = (arms, p, n = 40) => { let q; for (let i = 0; i < n; i++) q = arms.step(p.ee, p.hints, DT); return q; };

test('motion: mimic pose follows the operator upper arm and forearm within 8 degrees, hand on target', () => {
  for (const [u, f] of POSES.slice(0, 4)) {
    const p = operator(u, f), q = settle(G.createArms(), p);
    for (const side of R.ARMS) {
      const s = side === 'left' ? 1 : -1, T = G.fk({ ...G.stanceQ(), ...q[side] });
      const el = pt(T, `${side}_elbow_link`);
      const upper = degrees(minus(el, pt(T, `${side}_shoulder_roll_link`)), [s * u[0], u[1], u[2]]);
      const fore = degrees(minus(pt(T, `${side}_wrist_yaw_link`), el), [s * f[0], f[1], f[2]]);
      assert.ok(upper < 8 && fore < 8, `${side} ${JSON.stringify([u, f])} upper ${upper.toFixed(1)} fore ${fore.toFixed(1)}`);
      assert.ok(handError(side, q[side], p.ee[side]) < 0.004, 'hand');
    }
  }
});

test('motion: jumps in the operator pose stay inside joint limits and speed/acceleration limits, hand stays on the sim hand', () => {
  const arms = G.createArms(), M = G.MOTION;
  let at = operator(...POSES[0]).ee, prev = settle(arms, operator(...POSES[0])), vel = null;
  for (const [u, f] of POSES) {
    const p = operator(u, f), path = travel(at, p.ee);
    at = p.ee;
    for (let i = 0; i < 30; i++) {
      const ee = path[Math.min(i, path.length - 1)], q = arms.step(ee, p.hints, DT);
      for (const side of R.ARMS) {
        for (const n of G.armNames(side)) {
          const j = G.model().byName[n], v = (q[side][n] - prev[side][n]) / DT;
          assert.ok(q[side][n] >= j.lower - 1e-9 && q[side][n] <= j.upper + 1e-9, `${n} limit`);
          assert.ok(Math.abs(v) <= (/wrist_(pitch|yaw)/.test(n) ? 22 : 37) + 1e-6, `${n} speed ${v}`);
        }
        assert.ok(handError(side, q[side], ee[side]) < 0.006, `${side} hand ${handError(side, q[side], ee[side])}`);
      }
      prev = q;
    }
  }
  // with the hand held still, a new elbow hint moves the arm smoothly: no branch jump, bounded speed and acceleration
  const still = operator(...POSES[1]), moved = { ee: still.ee, hints: operator([1, -0.3, 0.2], [0, 0.6, 0.6]).hints };
  prev = settle(arms, still);
  vel = null;
  for (let i = 0; i < 40; i++) {
    const q = arms.step(moved.ee, moved.hints, DT);
    for (const side of R.ARMS) for (const n of G.armNames(side)) {
      const v = (q[side][n] - prev[side][n]) / DT;
      assert.ok(Math.abs(v) <= M.vel * 1.25, `${n} speed ${v}`);
      if (vel) assert.ok(Math.abs(v - vel[side][n]) / DT <= M.acc * 1.5, `${n} acc ${(v - vel[side][n]) / DT}`);
    }
    vel = Object.fromEntries(R.ARMS.map((s) => [s, Object.fromEntries(G.armNames(s).map((n) => [n, (q[s][n] - prev[s][n]) / DT]))]));
    prev = q;
  }
});

test('motion: an unchanged operator pose gives a motionless arm, and no sim time means no movement', () => {
  const arms = G.createArms(), p = operator(...POSES[2]);
  const a = settle(arms, p, 60), b = arms.step(p.ee, p.hints, DT);
  for (const side of R.ARMS) for (const n of G.armNames(side)) assert.ok(Math.abs(a[side][n] - b[side][n]) < 2e-3, `${n} drifts ${a[side][n] - b[side][n]}`);
  assert.deepEqual(arms.step(operator(...POSES[0]).ee, null, 0), b);
});

test('motion: elbows, forearms and palms stay out of the torso, head, table and each other', () => {
  const arms = G.createArms();
  let at = rest();
  const go = (p) => { for (const ee of travel(at, p.ee)) arms.step(ee, p.hints, DT); at = p.ee; return settle(arms, p); };
  const check = (q, what) => {
    for (const side of R.ARMS) assert.ok(G.clearance(side, q[side], q[side === 'left' ? 'right' : 'left']) > -0.012, `${what} ${side} ${G.clearance(side, q[side], q[side === 'left' ? 'right' : 'left'])}`);
  };
  check(go({ ee: rest() }), 'rest');
  // operator crossing the chest, pulling the elbows in, reaching low
  for (const [u, f] of [[[0.3, -0.8, 0.5], [-1, 0.1, 0.4]], [[-0.3, -1, 0.1], [-0.5, 0.5, 0.3]], [[0.1, -1, 0.1], [0, -0.3, 1]], ...POSES]) check(go(operator(u, f)), JSON.stringify([u, f]));
  for (const x of [-0.18, 0, 0.18]) check(go({ ee: { left: { x: Math.max(0.03, x), y: 0.775, z: 0.2 }, right: { x: Math.min(-0.03, x), y: 0.775, z: 0.25 } } }), `cube ${x}`);
});

test('motion: during a whole policy episode the drawn hand stays on the sim hand', () => {
  const ep = CR.runner.createEpisode(1847), arms = G.createArms();
  let worst = 0;
  for (let i = 0; !ep.done && i < 3600; i++) {
    CR.runner.stepEpisode(ep);
    if (i % 4) continue;
    const ee = Object.fromEntries(R.ARMS.map((a) => [a, R.fk(a, ep.robot.q[a]).ee]));
    const q = arms.step(ee, null, 4 / 60);
    for (const a of R.ARMS) worst = Math.max(worst, handError(a, q[a], ee[a]));
  }
  assert.ok(worst < 0.006, `worst ${worst}`);
});

test('motion: a warm solve of both arms takes a few milliseconds at most', () => {
  const arms = G.createArms(), ms = [];
  settle(arms, operator(...POSES[0]), 5);
  for (let i = 0; i < 90; i++) {
    const p = operator([0.2 + i / 200, -1 + i / 150, 0.1 + i / 150], [0, -0.2 + i / 100, 1]), t = performance.now();
    arms.step(p.ee, p.hints, DT);
    ms.push(performance.now() - t);
  }
  ms.sort((a, b) => a - b);
  assert.ok(ms[45] < 8, `median ${ms[45]} ms for both arms`); // loose: the PC may be busy
});

test('motion: each arm sweeps 170 degrees from outward to far across the body without entering the torso', () => {
  const rad = Math.PI / 180;
  for (const side of R.ARMS) {
    const s = side === 'left' ? 1 : -1, arms = G.createArms(), az = [];
    for (let i = 0; i <= 180; i++) { // human angle +90 (out to the side) to -90 (across)
      const th = (90 - i) * rad, dir = (el) => [Math.sin(th) * Math.cos(el * rad), Math.sin(el * rad), Math.cos(th) * Math.cos(el * rad)];
      const p = operator(dir(-30), dir(5)); // operator() mirrors x per side, so + is outward for both arms
      const q = arms.step(p.ee, p.hints, DT), S = R.SHOULDER[side], e = p.ee[side];
      az.push(Math.atan2(s * (e.x - S.x), e.z - S.z) / rad);
      const T = G.fk({ ...G.stanceQ(), ...q[side] }), el = pt(T, `${side}_elbow_link`), wr = pt(T, `${side}_wrist_yaw_link`), g = G.graspPoint(side, T);
      const mid = (a, b) => a.map((v, k) => (v + b[k]) / 2);
      for (const c of [el, mid(el, wr), wr, mid(wr, g), g]) assert.ok(!(Math.abs(c[0]) < 0.108 && c[1] > 0.81 && c[1] < 1.128 && c[2] > -0.091 && c[2] < 0.06), `${side} at ${90 - i} deg: ${c.map((v) => v.toFixed(3))} in torso`);
      assert.ok(handError(side, q[side], e) < 0.01, `${side} hand at ${90 - i} deg ${handError(side, q[side], e)}`);
    }
    assert.ok(Math.max(...az) - Math.min(...az) > 150, `${side} range ${Math.min(...az)} .. ${Math.max(...az)}`);
  }
});

test('motion: with room to move the wrist and fingers copy the operator hand, and the hand stays on target', () => {
  const p = operator([0.3, -0.3, 1], [0, 0.6, 0.6]), plain = settle(G.createArms(), p);
  const hand = { finger: { x: 0, y: 0.9, z: 0.6 }, palm: { x: 0, y: -0.2, z: 1 }, curl: {}, share: 1 };
  const q = settle(G.createArms(), { ee: p.ee, hints: Object.fromEntries(R.ARMS.map((s) => [s, { ...p.hints[s], ...hand }])) });
  for (const side of R.ARMS) {
    const off = (qs) => { const T = G.fk({ ...G.stanceQ(), ...qs[side] })[`${side === 'left' ? 'L' : 'R'}_hand_base_link`]; return [degrees([-T[1], -T[5], -T[9]], [0, 0.9, 0.6]), degrees([-T[0], -T[4], -T[8]], [0, -0.2, 1])]; };
    const [finger, palm] = off(q);
    assert.ok(finger < 25 && palm < 35 && off(plain)[1] > 60, `${side} fingers ${finger.toFixed(0)}, palm ${off(plain)[1].toFixed(0)} -> ${palm.toFixed(0)} degrees off`);
    assert.ok(handError(side, q[side], p.ee[side]) < 0.004, 'hand');
  }
});

test('hand: fingers copy the operator curl inside the joint limits, and a grip only closes them further', () => {
  const curl = { index: 0.2, middle: 1.6, ring: 9, pinky: 0, thumb: 0 }, lim = G.model().byName;
  const open = G.handQ('left', 0, curl), shut = G.handQ('left', 1, curl);
  assert.equal(open.L_index_proximal_joint, 0);
  assert.ok(Math.abs(open.L_middle_proximal_joint - 0.65) < 1e-9);
  for (const [n, v] of [...Object.entries(open), ...Object.entries(shut)]) assert.ok(v >= lim[n].lower && v <= lim[n].upper, `${n} ${v}`);
  for (const n in open) assert.ok(shut[n] >= open[n], n);
});

test('motion: a sudden change of pose does not leave the elbow in a wrong solution', () => {
  // both stayed 60 to 140 degrees off for good when the arm was only solved onward from its last pose
  for (const [a, b] of [[[[0.6, -0.4, -0.1], [0.3, 0.7, 0.4]], [[0.9, 0, 0.3], [0.1, -1, 0.1]]], [[[0.3, 0.2, 0.2], [-0.5, -0.9, 0.7]], [[0.3, -0.7, 0.2], [0, 0.9, 0.9]]]]) {
    const arms = G.createArms();
    settle(arms, operator(...a), 90);
    const q = settle(arms, operator(...b), 90);
    for (const side of R.ARMS) {
      const s = side === 'left' ? 1 : -1, T = G.fk({ ...G.stanceQ(), ...q[side] }), [u, f] = b, el = pt(T, `${side}_elbow_link`);
      const off = Math.max(degrees(minus(el, pt(T, `${side}_shoulder_roll_link`)), [s * u[0], u[1], u[2]]), degrees(minus(pt(T, `${side}_wrist_yaw_link`), el), [s * f[0], f[1], f[2]]));
      assert.ok(off < 25, `${side} ${off.toFixed(0)} degrees off`);
    }
  }
});
