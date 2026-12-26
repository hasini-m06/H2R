// Solid arms: the G1 arm and hand that are drawn (core/g1.js) are also what collides. Each forearm, palm and finger
// is a chain of spheres placed from the drawn pose, every sim step:
//   - table and bins stop the arm: the grasp point is pushed back out and the joints follow it;
//   - free cubes are pushed by the spheres (core/physics.js), and stop the arm when they cannot get out of its way;
//   - each finger speeds up and brakes like a real one, rests where it touches something, and folds away from a bin wall.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined') { // browser pages load these by <script>
    require('../assets/g1/g1-model.js');
    require('./g1.js');
    require('./physics.js');
  }
  const RB = () => CR.robot, G = () => CR.g1;

  const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];
  const MOVE = 0.004; // m: longest move between two contact checks, half a bin wall
  const TOL = { solid: 0.0005, cube: 0.003 }; // m of overlap before the arm is stopped; a cube first gets the chance to slide away
  // m between a finger and a thing: below the first it backs off, below the second it comes no closer.
  const ZONE = { bin: [0.01, 0.013], table: [0, 0.001], cube: [0, 0.001], held: [-0.002, 0] };
  const CLOSING = { vel: 3, acc: 40, range: [0, 1] }, SETTLING = { vel: 0.4, acc: 5, range: [0, 1] }, CURLING = { vel: 5, acc: 60 }; // finger closure per s, s^2 (0 = open, 1 = closed); SETTLING: on a held cube; CURLING: rad, a copied hand
  const LAG = { index: 0, middle: 0.05, ring: 0.1, thumb: 0.2, pinky: 0.2 }; // closure each finger follows the index by: people never close all five as one
  const RELAXED = { thumb: 0.1, index: 0.12, middle: 0.17, ring: 0.22, pinky: 0.28 }; // an idle hand with nothing near hangs slightly curled
  const TOUCH = 0.004; // m: a fingertip pad this close to a cube is on it (the fingers stop within one closure step of it)
  const NEAR = 0.16; // m: a cube centre further than this from every palm sphere cannot touch the hand

  const d3 = (a, b) => { const x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2]; return Math.sqrt(x * x + y * y + z * z); };
  const vec = (p) => [p.x, p.y, p.z];

  // Gap between a sphere and an axis-aligned box of half-sizes h around c (negative = overlap) and the way out.
  function boxGap(p, r, c, h) {
    const l = [p[0] - c[0], p[1] - c[1], p[2] - c[2]], near = l.map((v, k) => Math.min(h[k], Math.max(-h[k], v)));
    const d = l.map((v, k) => v - near[k]), len = Math.hypot(d[0], d[1], d[2]);
    if (len > 1e-9) return { gap: len - r, n: d.map((v) => v / len) };
    let k = 0;
    for (let j = 1; j < 3; j++) if (h[j] - Math.abs(l[j]) < h[k] - Math.abs(l[k])) k = j;
    const n = [0, 0, 0];
    n[k] = l[k] >= 0 ? 1 : -1;
    return { gap: Math.abs(l[k]) - h[k] - r, n };
  }

  const rim = () => CR.world.TABLE.top + CR.world.BIN.height; // nothing fixed is higher than this
  const cubeGap = (p, r, cube) => CR.physics.sphereCube(p, r, cube, CR.world.CUBE / 2);
  const reaches = (p, r, box) => [0, 1, 2].every((k) => Math.abs(p[k] - box.c[k]) < box.h[k] + r);

  function create(robot) {
    const arms = G().createArms(), closure = {}, fingers = {}, still = (list) => Object.fromEntries(Object.entries(list).map(([k, at]) => [k, { at, v: 0 }]));
    for (const side of RB().ARMS) {
      closure[side] = Object.fromEntries(FINGERS.map((f) => [f, Math.max(RELAXED[f], robot.grip[side])]));
      fingers[side] = { shut: still(closure[side]), open: still(G().openHand()) };
    }
    const body = { arms, closure, fingers, q: null, T: null, spheres: null };
    place(body, robot, null, 0);
    return body;
  }

  const grasps = (robot) => Object.fromEntries(RB().ARMS.map((a) => [a, RB().fk(a, robot.q[a]).ee]));

  // Solve the drawn pose for the robot's grasp points and put the spheres on it.
  function place(body, robot, hints, dt) {
    const drawn = body.arms.step(grasps(robot), hints, dt), open = (s) => Object.fromEntries(Object.entries(body.fingers[s].open).map(([k, v]) => [k, v.at]));
    body.q = Object.assign(G().stanceQ(), ...RB().ARMS.map((s) => ({ ...drawn[s], ...G().handQ(s, body.closure[s], null, open(s)) })));
    body.T = G().fk(body.q);
    body.spheres = Object.fromEntries(RB().ARMS.map((s) => [s, G().armSpheres(s, body.T)]));
  }

  // What stops a part: the forearm and palm meet the real table and bin walls. Fingers keep out of a whole bin, walls and
  // opening alike: a finger that folds above the opening would hook its tip behind the wall.
  function obstacles(world) {
    if (world.obstacles) return world.obstacles;
    const all = CR.physics.statics(world), B = CR.world.BIN, T = CR.world.TABLE, w = B.inner + B.wall;
    const keepOut = world.bins.map((b) => ({ c: [b.x, T.top + B.height / 2, b.z], h: [w, B.height / 2, w], bin: true }));
    return (world.obstacles = { all, fingers: [...all.filter((b) => !b.bin), ...keepOut] });
  }

  // Overlaps of a sphere with the table, the bins and the cubes this hand does not hold: calls hit(gap, n, allowed overlap).
  function touching(world, side, p, r, part, hit) {
    if (p[1] - r < rim()) for (const box of FINGERS.includes(part) ? obstacles(world).fingers : obstacles(world).all) if (reaches(p, r, box)) { const g = boxGap(p, r, box.c, box.h); hit(g.gap, g.n, TOL.solid); }
    for (const c of world.cubes) if (c.heldBy !== side && c.leaving !== side && d3(p, vec(c.pos)) < r + CR.world.CUBE) { const g = cubeGap(p, r, c); hit(g.gap, g.n, TOL.cube); }
  }

  // Move one hand from where it was to where the servo took it, in short moves, pushing it out of whatever it meets.
  function stopArm(world, robot, side, from, spheres) {
    const to = vec(RB().fk(side, robot.q[side]).ee), start = vec(from), n = Math.max(1, Math.ceil(d3(to, start) / MOVE));
    const off = [0, 0, 0];
    let blocked = false;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) off[k] += (to[k] - start[k]) / n;
      for (let it = 0; it < 6; it++) {
        let worst = 1e-6, way = null;
        for (const s of spheres) touching(world, side, [s.p[0] + off[0], s.p[1] + off[1], s.p[2] + off[2]], s.r, s.part, (gap, dir, tol) => { if (-gap - tol > worst) [worst, way] = [-gap - tol, dir]; });
        if (!way) break;
        blocked = true;
        for (let k = 0; k < 3; k++) off[k] += way[k] * worst;
      }
    }
    return blocked ? { x: start[0] + off[0], y: start[1] + off[1], z: start[2] + off[2] } : null;
  }

  // Free space (m, negative = overlap) between each finger and the nearest bin, table, free cube and held cube at closures c and open-hand
  // angles `open`; only what is within reach of a check is measured, the rest stays Infinity.
  function fingerGaps(world, body, side, c, open) {
    const out = Object.fromEntries(FINGERS.map((f) => [f, { bin: Infinity, table: Infinity, cube: Infinity, held: Infinity }])), fixed = obstacles(world).fingers;
    for (const { p, r, part } of G().fingerSpheres(side, G().handQ(side, c, null, open), body.T)) {
      const o = out[part], m = r + ZONE.bin[1];
      if (p[1] - m < rim()) for (const b of fixed) if (reaches(p, m, b)) { const k = b.bin ? 'bin' : 'table'; o[k] = Math.min(o[k], boxGap(p, r, b.c, b.h).gap); }
      for (const cube of world.cubes) {
        const k = cube.heldBy === side ? 'held' : 'cube';
        if (cube.leaving !== side && d3(p, vec(cube.pos)) < r + CR.world.CUBE) o[k] = Math.min(o[k], cubeGap(p, r, cube).gap);
      }
    }
    return out;
  }

  // One finger joint value on its way to goal: speeds up, then brakes in time, like a muscle or a small motor.
  function ease(s, goal, lim, dt) {
    if (!Number.isFinite(goal)) return { at: s.at, v: 0 }; // one bad tracking frame must not stick
    const gap = goal - s.at, dv = lim.acc * dt, brake = Math.sqrt(dv * dv / 4 + 2 * lim.acc * Math.abs(gap)) - dv / 2; // the fastest that still stops at the goal
    const v = s.v + Math.max(-dv, Math.min(dv, Math.sign(gap) * Math.min(lim.vel, brake, Math.abs(gap) / dt) - s.v));
    if (lim.range && (s.at + v * dt < lim.range[0] || s.at + v * dt > lim.range[1])) return { at: Math.min(lim.range[1], Math.max(lim.range[0], s.at + v * dt)), v: 0 };
    return (goal - s.at - v * dt) * gap < 0 && Math.abs(v) <= 2 * dv ? { at: goal, v: 0 } : { at: s.at + v * dt, v };
  }

  // Move each finger toward the commanded closure. In reach of things it stops where it touches one and stays there; one
  // that is pressed in folds away from a bin, or opens off a cube or the table: never the other way, which would lead
  // through the thing it touches. ZONE keeps a gap between "back off" and "come closer", so a finger rests instead of trembling.
  function moveFingers(body, world, side, grip, curl, dt) {
    const F = body.fingers[side], palm = body.spheres[side].filter((s) => s.part === 'palm'), wish = G().openHand(curl);
    const near = palm.some(({ p }) => p[1] - NEAR < rim() || world.cubes.some((c) => d3(p, vec(c.pos)) < NEAR));
    const closures = () => Object.fromEntries(FINGERS.map((f) => [f, F.shut[f].at])), opens = () => Object.fromEntries(Object.entries(F.open).map(([k, s]) => [k, s.at]));
    const here = near && fingerGaps(world, body, side, closures(), opens()), next = { shut: {}, open: {} }, off = {};
    for (const f of FINGERS) {
      const g = here && here[f];
      off[f] = (g && Object.keys(ZONE).find((k) => g[k] < ZONE[k][0])) || null;
      const rest = near || curl ? 0 : RELAXED[f], lag = Math.min(1, Math.max(0, grip * (1 + LAG.pinky) - LAG[f]));
      next.shut[f] = ease(F.shut[f], off[f] === 'bin' ? 1 : off[f] ? 0 : Math.max(rest, lag), g && g.held < TOUCH && grip >= 0.9 ? SETTLING : CLOSING, dt);
    }
    for (const k of Object.keys(F.open)) { const f = k.split('_')[0]; next.open[k] = ease(F.open[k], off[f] && off[f] !== 'bin' ? Math.min(F.open[k].at, wish[k]) : wish[k], CURLING, dt); }
    if (here) {
      const at = (list) => Object.fromEntries(Object.entries(list).map(([k, s]) => [k, s.at]));
      const then = fingerGaps(world, body, side, at(next.shut), at(next.open));
      for (const f of FINGERS) {
        const closer = (k) => then[f][k] < ZONE[k][1] && then[f][k] < here[f][k] - 1e-6;
        if (!Object.keys(ZONE).some((k) => k !== off[f] && closer(k))) continue;
        next.shut[f] = { at: F.shut[f].at, v: 0 }; // it ran into something: rest there
        for (const k of Object.keys(F.open)) if (k.split('_')[0] === f) next.open[k] = { at: F.open[k].at, v: 0 };
      }
    }
    body.fingers[side] = next;
    body.closure[side] = Object.fromEntries(FINGERS.map((f) => [f, next.shut[f].at]));
  }

  // Stop each arm on its way from the grasp points `from`; the joints and their speed follow. Says whether one was stopped.
  function halt(body, world, robot, from, before, dt) {
    let any = false;
    for (const side of RB().ARMS) {
      const at = stopArm(world, robot, side, from[side], body.spheres[side]);
      if (!at) continue;
      any = true;
      const q0 = RB().ik(side, before[side]).q, max = RB().MAX_JOINT_VEL;
      robot.q[side] = RB().ik(side, at).q;
      robot.qd[side] = robot.q[side].map((v, j) => Math.max(-max, Math.min(max, (v - q0[j]) / dt)));
    }
    return any;
  }

  // One sim step, after the servos moved robot.q from the grasp points `before`: stops the arms, moves the fingers,
  // and leaves the moving spheres in world.hands for core/physics.js.
  function step(body, world, robot, before, hints, dt) {
    const old = body.spheres;
    halt(body, world, robot, before, before, dt);
    for (const side of RB().ARMS) moveFingers(body, world, side, robot.grip[side], hints && hints[side] && hints[side].curl, dt);
    place(body, robot, hints, dt);
    // the wrist and fingers turned on the way: check the new pose too
    for (let i = 0; i < 2 && halt(body, world, robot, grasps(robot), before, dt); i++) place(body, robot, hints, dt);
    const now = grasps(robot), per = (a, b) => [0, 1, 2].map((k) => (b[k] - a[k]) / dt);
    world.hands = RB().ARMS.map((arm) => {
      const carried = per(vec(before[arm]), vec(now[arm]));
      return {
        arm,
        // a finger gives way when it closes on something: only the hand's own motion pushes through it
        spheres: body.spheres[arm].map((s, i) => { const p = old[arm][i].p, v = per(p, s.p); return { p, r: s.r, v, push: FINGERS.includes(s.part) ? carried : v }; }),
      };
    });
    // a cube just let go is still between the fingers: it may touch that hand again once it is out of it
    for (const c of world.cubes) if (c.leaving && (c.heldBy || !body.spheres[c.leaving].some((s) => cubeGap(s.p, s.r, c).gap < 0))) c.leaving = null;
  }

  // Does this hand have the cube between its fingers: at least two of them on it, and the thumb or palm on it too?
  function grips(body, side, cube) {
    const on = new Set(body.spheres[side].filter((s) => cubeGap(s.p, s.r, cube).gap < TOUCH).map((s) => s.part));
    return (on.has('thumb') || on.has('palm')) && FINGERS.filter((f) => f !== 'thumb' && on.has(f)).length >= 2;
  }

  CR.handPhysics = { create, step, grips, boxGap, CLOSING };
  if (typeof module !== 'undefined') module.exports = CR;
})();
