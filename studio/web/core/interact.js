// Live disturbances a judge can apply mid-episode (bump the grasp, throw a sorted cube back, drag a cube).
// Pure state edits on an episode: the policy re-observes and recovers on its own. Seeded, so replays match.
// score() counts what the robot did, keeping the judge's disturbances out of it.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const W = () => CR.world;

  const PUSH = 0.5, POP = 0.4, SPIN = 2, DROP_HEIGHT = 0.05, TOSS = 0.05, EXTRA_TIME = 15, GRAB_LIFT = 0.03, EDGE_REACH = 0.4;
  const USER = 'user';

  const log = (ep, kind, color) => ep.events.push({ t: +ep.world.t.toFixed(3), type: 'disturbance', color, arm: null, kind });

  // A fresh stream per disturbance: determined by the episode seed and how many came before.
  function nextRng(ep) {
    ep.disturbances = (ep.disturbances || 0) + 1;
    return W().rng((ep.seed ^ Math.imul(ep.disturbances, 0x9e3779b1) ^ 0xd157) >>> 0);
  }

  // Hand the cube back to physics as a dynamic body that keeps its current vel.
  function release(ep, cube) {
    CR.grasp.letGo(cube);
    ep.pendingRelease.add(cube);
  }

  function bumpGrasp(ep) {
    const cube = ep.world.cubes.find((c) => c.heldBy && c.heldBy !== USER);
    if (!cube) return false;
    const r = nextRng(ep), a = r.range(0, 2 * Math.PI), T = W().TABLE;
    // a cube slides up to ~0.3 m after landing: aim the push back inboard if it would leave the table
    const aim = (d, p, lo, hi) => (p + d * EDGE_REACH > hi || p + d * EDGE_REACH < lo ? -d : d);
    const dx = aim(Math.cos(a), cube.pos.x, T.minX, T.maxX);
    // never knock it backward: behind the bins is out of the G1's reach, so it could never be recovered
    const toward = -Math.abs(Math.sin(a)) * 0.5, dz = cube.pos.z + toward * EDGE_REACH < T.minZ ? 0 : toward;
    cube.vel = [cube.vel[0] + PUSH * dx, cube.vel[1] + POP, Math.min(cube.vel[2], 0) + PUSH * dz];
    cube.spin = [r.range(-SPIN, SPIN), r.range(-SPIN, SPIN), r.range(-SPIN, SPIN)];
    release(ep, cube);
    log(ep, 'bump', cube.color);
    return true;
  }

  function freeSpot(ep, cube, r) {
    const S = W().SPAWN, others = ep.world.cubes.filter((c) => c !== cube);
    for (let i = 0; i < 100; i++) {
      const p = { x: r.range(S.minX, S.maxX), z: r.range(S.minZ, S.maxZ) };
      if (others.every((c) => Math.hypot(c.pos.x - p.x, c.pos.z - p.z) >= S.minGap)) return p;
    }
    return null;
  }

  function throwBack(ep, color) {
    if (failed(ep)) return false;
    const sorted = (c) => !c.heldBy && W().cubeInBin(ep.world, c);
    const cube = ep.world.cubes.find((c) => (color ? c.color === color : true) && sorted(c));
    if (!cube) return false;
    const r = nextRng(ep), spot = freeSpot(ep, cube, r);
    if (!spot) return false;
    cube.pos = { x: spot.x, y: W().TABLE.top + W().CUBE / 2 + DROP_HEIGHT, z: spot.z };
    cube.vel = [r.range(-TOSS, TOSS), 0, r.range(-TOSS, TOSS)];
    cube.spin = [0, 0, 0];
    cube.rot = { x: 0, y: 0, z: 0, w: 1 };
    release(ep, cube);
    log(ep, 'throwBack', cube.color);
    revive(ep);
    return true;
  }

  // A disturbance after success reopens the episode (a failed one stays failed: callers refuse it).
  function revive(ep) {
    if (ep.done && ep.success) {
      ep.done = false;
      ep.success = false;
      ep.failure = null;
      log(ep, 'resume', null);
    }
    ep.opts = { ...ep.opts, maxTime: Math.max(ep.opts.maxTime, ep.world.t + EXTRA_TIME) };
  }
  const failed = (ep) => ep.done && !ep.success;

  // Teleport one free cube (unsorted ones first) to a seeded free spot: the "move a cube" button.
  function nudgeCube(ep) {
    if (failed(ep)) return false;
    const free = ep.world.cubes.filter((c) => !c.heldBy), open = free.filter((c) => !W().cubeInBin(ep.world, c));
    const pool = open.length ? open : free;
    if (!pool.length) return false;
    const r = nextRng(ep), cube = pool[Math.floor(r.next() * pool.length)], spot = freeSpot(ep, cube, r);
    return !!spot && moveCube(ep, cube.color, spot) && dropCube(ep, cube.color);
  }

  // Robot-only counts for the live scoreboard. Call after every step: a miss has no colour, so it is charged to the
  // cube the policy is after right then. After a judge disturbance, a drop is not the robot's until it grasps that
  // cube again, and its next attempt is not a retry. A cube resting in another bin is "wrong bin", not a drop.
  function score(ep) {
    const t = ep.tally || (ep.tally = { read: 0, drops: 0, retries: 0, cube: {} });
    const of = (color) => t.cube[color] || (t.cube[color] = { tries: 0, judged: false, last: null });
    const wrongBin = (cube) => ep.world.bins.some((b) => b.color !== cube.color && W().cubeInBin(ep.world, { ...cube, color: b.color }));
    const find = (color) => ep.world.cubes.find((c) => c.color === color);
    for (; t.read < ep.events.length; t.read++) {
      const e = ep.events[t.read];
      const color = e.type === 'miss' ? ep.lastCall?.meta.task?.color : e.color;
      if (!color) continue;
      const c = of(color);
      if (e.type === 'disturbance') Object.assign(c, { judged: true, fresh: true, last: null });
      else if (e.type === 'grasp' || e.type === 'miss') {
        if (c.tries++ && !c.fresh) t.retries++;
        Object.assign(c, { judged: false, fresh: false, last: e.type === 'miss' ? 'missed grip' : null });
      } else if (e.type === 'release' || e.type === 'slip') c.judged = false;
      else if (e.type === 'place') c.last = null;
      else if (e.type === 'drop' && !c.judged && !wrongBin(find(color))) {
        t.drops++;
        c.last = 'dropped';
      }
    }
    const cubes = ep.plan.map((color) => {
      const cube = find(color), sorted = W().cubeInBin(ep.world, cube);
      // labels (CR.runRecord.LABELS) describe a finished episode only
      const label = !ep.done || sorted ? null : wrongBin(cube) && !of(color).judged ? 'wrong bin' : of(color).last || 'unfinished';
      return { color, sorted, label, byJudge: sorted && of(color).judged };
    });
    return { cubes, sorted: cubes.filter((c) => c.sorted).length, total: cubes.length, drops: t.drops, retries: t.retries, falls: null, time: ep.world.t };
  }

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const MAX_DRAG_SPEED = 0.4; // m/s
  const capSpeed = (v) => { const m = Math.hypot(...v); return m > MAX_DRAG_SPEED ? v.map((c) => (c * MAX_DRAG_SPEED) / m) : v; };

  function moveCube(ep, color, { x, z }) {
    const cube = ep.world.cubes.find((c) => c.color === color);
    if (!cube || failed(ep) || (cube.heldBy && cube.heldBy !== USER)) return false;
    const T = W().TABLE, h = W().CUBE / 2, k = W().SIM_HZ;
    // carried above the bin walls, so a drop over a bin never starts inside a wall
    const next = { x: clamp(x, T.minX + h, T.maxX - h), y: T.top + W().BIN.height + h + GRAB_LIFT, z: clamp(z, T.minZ + h, T.maxZ - h) };
    const grabbing = cube.heldBy !== USER;
    // pointer events don't arrive at the sim rate, so the estimate is capped to keep pushes and drops gentle
    cube.vel = grabbing ? [0, 0, 0] : capSpeed([(next.x - cube.pos.x) * k, (next.y - cube.pos.y) * k, (next.z - cube.pos.z) * k]);
    cube.spin = [0, 0, 0];
    cube.heldBy = USER;
    cube.pos = next;
    ep.pendingRelease.delete(cube);
    return true;
  }

  function dropCube(ep, color) {
    const cube = ep.world.cubes.find((c) => c.color === color);
    if (!cube || cube.heldBy !== USER) return false;
    cube.vel = capSpeed(cube.vel);
    release(ep, cube);
    log(ep, 'drag', cube.color);
    revive(ep);
    return true;
  }

  CR.interact = { bumpGrasp, throwBack, moveCube, dropCube, nudgeCube, score };
  if (typeof module !== 'undefined') module.exports = CR;
})();
