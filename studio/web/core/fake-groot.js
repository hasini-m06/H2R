// MOCK "GR00T-N1.6-like" policy. NOT NVIDIA GR00T: no weights, no neural network.
// It copies the interface shape only: get_action(obs) -> action chunk (H x 43), with
//   "System 2" = language parser that turns the instruction into an ordered sub-goal plan,
//   "System 1" = scripted IK expert rolled out H steps, then a flow-matching style
//                Euler "denoise" from seeded noise to that reference (+ small residual error).
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const R = () => CR.robot;

  const CONTROL_HZ = 20;
  const ACTION_HORIZON = 16;
  const EXEC_STEPS = 8; // receding horizon: execute 8 of 16, then re-query
  const DENOISE_STEPS = 4;
  const NOISE_STD = 0.5;
  const H = { hover: 0.88, drop: 0.85, liftClear: 0.87 }; // absolute heights over the 0.75 m table
  const TOL = { xz: 0.012, coarse: 0.04, y: 0.012, near: 0.035, sure: 0.007 };
  const LOW = 0.015; // m above the goal: below this the hand is level with the cube
  const BIN_INNER = 0.05; // = CR.world.BIN.inner
  // m/s along straight Cartesian moves: travel at hover height, careful near the cube and bin, easing in over the last cm
  const SPEED = { travel: 0.25, careful: 0.18, ease: 8, creep: 0.08 }; // ease: 1/s, speed per metre still to go
  const CAREFUL = ['descend', 'lower', 'lift'];
  const GRIP_SPEED = 4; // closure per second: the fingers take a quarter of a second to close or open

  const MODEL_CARD = {
    name: 'GR00T-N1.6-like mock',
    disclaimer: 'Scripted stand-in with the GR00T N1.x interface shape. Not NVIDIA GR00T, no learned weights.',
    controlHz: CONTROL_HZ, actionHorizon: ACTION_HORIZON, execSteps: EXEC_STEPS, denoiseSteps: DENOISE_STEPS,
  };

  // "System 2": colours in order of first mention; none mentioned -> default order.
  function parseInstruction(text, includeFourthCube = false) {
    const found = [];
    // Explicit lime/green mentions stay actionable for the policy's observation parser too;
    // the mode only controls the no-colour default and whether the object exists in the scene.
    const re = /\b(red|blue|yellow|lime|green)\b/gi;
    let m;
    while ((m = re.exec(String(text || ''))) !== null) {
      const raw = m[1].toLowerCase(), c = raw === 'green' ? 'lime' : raw;
      if (!found.includes(c)) found.push(c);
    }
    return found.length ? found : includeFourthCube ? ['red', 'blue', 'yellow', 'lime'] : ['red', 'blue', 'yellow'];
  }

  const dxz = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
  const d3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  // A cube over the bin footprint and below drop height is placed (it may still be falling in).
  const inBin = (p, bin) => Math.abs(p.x - bin.x) < BIN_INNER && Math.abs(p.z - bin.z) < BIN_INNER && p.y < H.drop - 0.005;

  // Move above a point at hover height, then straight down. Returns { pos, arrived }.
  function approach(ee, goal, goalY) {
    const off = dxz(ee, goal);
    const high = ee.y > H.hover - 0.05;
    if (off > TOL.coarse) {
      return high ? { pos: { x: goal.x, y: H.hover, z: goal.z }, phase: 'approach' } : { pos: { x: ee.x, y: H.hover, z: ee.z }, phase: 'lift' };
    }
    if (off > TOL.xz && high) return { pos: { x: goal.x, y: H.hover, z: goal.z }, phase: 'align' };
    if (off > TOL.xz * 1.5 && ee.y < goalY + LOW) return { pos: { x: ee.x, y: H.hover, z: ee.z }, phase: 'lift' }; // off target and already low: up again, not sideways into the cube
    const arrived = Math.abs(ee.y - goalY) < TOL.y && off < TOL.xz * 0.5;
    return { pos: { x: goal.x, y: goalY, z: goal.z }, phase: 'descend', arrived };
  }

  // Scripted expert for the active arm. Returns ee target, gripper command and phase name.
  function expert(ee, grip, held, cube, bin) {
    if (held) {
      const a = approach(ee, bin, H.drop);
      const opening = grip < 0.95 && dxz(ee, bin) < TOL.coarse && ee.y < H.drop + 2 * TOL.y; // once begun, camera noise must not re-close it
      if (a.arrived || opening) return { pos: a.pos, grip: 0, phase: 'release' }; // must win over "finish closing" or release deadlocks
      if (grip < 0.95) return { pos: ee, grip: 1, phase: 'grasp' };
      if (a.phase === 'lift') return { pos: a.pos, grip: 1, phase: 'lift' };
      if (a.phase !== 'descend') return { pos: a.pos, grip: 1, phase: 'transport' };
      return { pos: a.pos, grip: 1, phase: 'lower' };
    }
    if (grip > 0.02 && dxz(ee, bin) < TOL.coarse && ee.y < H.drop + 2 * TOL.y) return { pos: ee, grip: 0, phase: 'release' }; // the cube is falling out: do not close on it again
    if (grip > 0.5 && !(cube && d3(ee, cube) < TOL.near)) return { pos: ee, grip: 0, phase: 'retreat' };
    // fingers already closing on the cube: finish, whatever the next noisy look says
    if (cube && grip > cube.open + 0.02 && d3(ee, cube) < TOL.near) return { pos: ee, grip: 1, phase: 'grasp' };
    const a = approach(ee, cube, cube.y);
    if (a.phase === 'descend' && ee.y > H.hover - 0.02 && cube.unsure > TOL.sure) return { pos: { x: cube.x, y: H.hover, z: cube.z }, grip: cube.open, phase: 'align' }; // look again before going down
    return { pos: a.pos, grip: a.arrived ? 1 : cube.open, phase: a.phase };
  }

  function stepToward(from, to, maxStep) {
    const d = d3(from, to);
    if (d <= maxStep) return to;
    const k = maxStep / d;
    return { x: from.x + (to.x - from.x) * k, y: from.y + (to.y - from.y) * k, z: from.z + (to.z - from.z) * k };
  }

  function readPerception(obs) {
    const cubes = {}, bins = {};
    for (const d of obs['video.ego_view'].detections) (d.kind === 'bin' ? bins : cubes)[d.color] = { ...d.pose3d };
    return { cubes, bins };
  }

  // Per-episode perception filter, shared with core/teach.js. Cube positions on the table are averaged (exponential moving
  // average) while a cube sits still, and restarted when one jumps (moved, dropped, bumped). The head camera also
  // sees the robot's own hands, whose true position is known from joint state: the mean gap is the camera's
  // extrinsic bias, which is subtracted from every detection, and the scatter around it is its noise. Averaging removes per-query noise only.
  const TRACK = { alpha: 0.15, jump: 0.03, sigmas: 3.5, hand: 0.08, enough: 6 }; // least weight of a new look (a plain mean until then); the jump that restarts the average: m, or this many times the camera's own scatter;
  // hand: how close (m) a closed hand must be to have moved the cube; enough: looks after which waiting for more gains little
  function createPerception() {
    const est = {}, gap = { x: 0, z: 0, n: 0, sq: 0 };
    const scatter = () => (gap.n > 2 ? Math.sqrt(gap.sq / (2 * (gap.n - 1))) : 0); // m per axis
    const jump = () => Math.max(TRACK.jump, TRACK.sigmas * scatter());
    // a closed hand moves the cube it holds or has just missed: older looks say nothing about where it is now
    const handled = (obs, p) => R().ARMS.some((arm) => obs[`state.${arm}_hand`][0] > 0.5 && d3(R().fk(arm, obs[`state.${arm}_arm`]).ee, p) < TRACK.hand);
    const calibrate = (obs) => {
      for (const arm of R().ARMS) {
        const seen = obs['detection.hands'] && obs['detection.hands'][arm];
        if (!seen) continue;
        const ee = R().fk(arm, obs[`state.${arm}_arm`]).ee;
        const dx = seen.x - ee.x - gap.x, dz = seen.z - ee.z - gap.z;
        gap.n += 1;
        gap.x += dx / gap.n; // running mean
        gap.z += dz / gap.n;
        gap.sq += (dx * dx + dz * dz) * (1 - 1 / gap.n); // squared scatter around it, x and z together
      }
    };
    const smooth = (color, p, fresh) => {
      const e = est[color], n = e ? e.n + 1 : 1, k = Math.max(1 / n, TRACK.alpha), still = e && !fresh && dxz(e, p) < jump() && Math.abs(e.y - p.y) < jump();
      return (est[color] = still ? { x: e.x + k * (p.x - e.x), y: e.y + k * (p.y - e.y), z: e.z + k * (p.z - e.z), n } : { ...p, n: 1 });
    };
    const unbias = (p) => ({ x: p.x - gap.x, y: p.y, z: p.z - gap.z, ...(p.n ? { unsure: p.n < TRACK.enough ? scatter() / Math.sqrt(p.n) : 0 } : {}) });
    return (obs) => {
      calibrate(obs);
      const { cubes, bins } = readPerception(obs), out = { cubes: {}, bins: {} };
      for (const [c, p] of Object.entries(cubes)) out.cubes[c] = unbias(smooth(c, p, handled(obs, p)));
      for (const [c, p] of Object.entries(bins)) out.bins[c] = unbias(p);
      return out;
    };
  }

  // Arm for a cube: latched once chosen (so camera noise near the midline can't swap hands mid-reach), else the nearer hand.
  const armFor = (color, cube, mem) => (mem && mem.latched === color && mem.arm ? mem.arm : R().nearestArm(cube));

  // Language gives scope + default order. A post-trained theta re-ranks the remaining cubes with an
  // object-relative score: -w * distance(previous placement bin, cube) + b[color]  (fit in core/h2r.js).
  // mem.latched keeps the current target until it is placed, so re-queries cannot flip targets.
  function pickTask(im, plan, bins, theta, mem) {
    for (const arm of R().ARMS) if (im.held[arm]) return { color: im.held[arm], arm };
    const open = plan.filter((color) => im.cubes[color] && bins[color] && !inBin(im.cubes[color], bins[color]));
    if (!open.length) return null;
    const pick = (color) => ({ color, arm: armFor(color, im.cubes[color], mem) });
    if (mem && open.includes(mem.latched)) return pick(mem.latched);
    if (!theta) return pick(open[0]);
    const ref = mem && mem.ref;
    const score = (c) => (ref ? -theta.w * dxz(ref, im.cubes[c]) : 0) + (theta.b[c] || 0);
    return pick(open.reduce((a, c) => (score(c) > score(a) ? c : a)));
  }

  // One imagined control step: expert -> IK -> velocity-limited joint move (same limits as the sim).
  function imagineStep(im, plan, bins, dt, theta, mem) {
    const rb = R();
    const task = pickTask(im, plan, bins, theta, mem);
    let phase = 'done';
    for (const arm of rb.ARMS) {
      const ee = rb.fk(arm, im.q[arm]).ee;
      const home = rb.fk(arm, rb.homeQ(arm)).ee;
      let cmd = { pos: home, grip: 0 };
      if (task && task.arm === arm) {
        cmd = expert(ee, im.grip[arm], im.held[arm], rb.reachGoal(arm, ee, im.cubes[task.color], Object.values(im.cubes).filter(Boolean)), bins[task.color]);
        phase = cmd.phase;
      }
      const top = CAREFUL.includes(phase) ? SPEED.careful : SPEED.travel;
      const speed = Math.min(top, Math.max(SPEED.creep, SPEED.ease * d3(ee, cmd.pos)));
      const goal = rb.ik(arm, stepToward(ee, cmd.pos, speed * dt)).q;
      const grip = rb.toward(im.grip[arm], cmd.grip, GRIP_SPEED * dt);
      rb.servoArm(im, arm, goal, grip, dt); // same servo as the plant
      updateImaginedHold(im, arm, task, bins);
    }
    return phase;
  }

  function updateImaginedHold(im, arm, task, bins) {
    const ee = R().fk(arm, im.q[arm]).ee;
    const color = im.held[arm];
    if (color) {
      if (im.grip[arm] < 0.5) {
        im.held[arm] = null;
        const b = bins[color];
        im.cubes[color] = { x: b.x, y: 0.785, z: b.z };
      } else im.cubes[color] = { ...ee };
      return;
    }
    const c = task && task.arm === arm ? im.cubes[task.color] : null;
    if (c && im.grip[arm] >= 0.8 && d3(ee, c) < TOL.near) im.held[arm] = task.color;
  }

  function initialImagination(obs, perceived) {
    const rb = R();
    const im = {
      q: { left: obs['state.left_arm'].slice(), right: obs['state.right_arm'].slice() },
      qd: { left: (obs['state.left_arm_vel'] || [0, 0, 0]).slice(), right: (obs['state.right_arm_vel'] || [0, 0, 0]).slice() },
      grip: { left: obs['state.left_hand'][0], right: obs['state.right_hand'][0] },
      gripVel: { left: (obs['state.left_hand_vel'] || [0])[0], right: (obs['state.right_hand_vel'] || [0])[0] },
      held: { left: null, right: null },
      cubes: { ...perceived.cubes },
    };
    for (const arm of rb.ARMS) {
      const ee = rb.fk(arm, im.q[arm]).ee;
      if (im.grip[arm] < 0.5) continue;
      for (const [color, p] of Object.entries(im.cubes)) if (d3(ee, p) < TOL.near * 1.5) im.held[arm] = color;
    }
    return im;
  }

  // "System 1": flow-matching style Euler integration noise -> reference over DENOISE_STEPS.
  const DRIFT = 0.9; // share of the model error carried to the next waypoint
  function denoise(ref, rnd, residual, error) {
    const dims = R().activeDims();
    const armDims = new Set(dims.filter((i) => i < R().LAYOUT.left_hand[0]));
    const goal = ref.map((row) => row.map((v, i) => {
      if (!armDims.has(i)) return v;
      error[i] = DRIFT * (error[i] || 0) + Math.sqrt(1 - DRIFT * DRIFT) * rnd.gauss() * residual;
      return v + error[i];
    }));
    let x = ref.map((row) => row.map((_, i) => (dims.includes(i) ? rnd.gauss() * NOISE_STD : 0)));
    const trace = [x];
    for (let k = 0; k < DENOISE_STEPS; k++) {
      const remaining = 1 - k / DENOISE_STEPS;
      x = x.map((row, h) => row.map((v, i) => v + ((goal[h][i] - v) / remaining) / DENOISE_STEPS));
      trace.push(x);
    }
    return { action: x, trace };
  }

  // GR00T-style per-body-part keys ("action.left_arm": H x 7, ...) sliced from the 43-D chunk.
  function splitByPart(action) {
    const out = {};
    for (const [part, [a, b]] of Object.entries(R().LAYOUT)) out['action.' + part] = action.map((row) => row.slice(a, b));
    return out;
  }

  // theta: optional post-trained parameters { w, b: {color: bias} }; null = base checkpoint.
  function createPolicy({ seed = 0, residual = 0.004, theta = null } = {}) {
    const rnd = CR.world.rng(seed);
    const planCache = new Map(), error = [];
    const mem = { latched: null, ref: null }; // per-episode policy memory (one policy per episode)
    const perceive = createPerception();
    function getAction(obs) {
      const t0 = (globalThis.performance || Date).now();
      const text = obs['annotation.human.task_description'];
      if (!planCache.has(text)) planCache.set(text, parseInstruction(text));
      const plan = planCache.get(text);
      const perceived = perceive(obs);
      const im = initialImagination(obs, perceived);
      if (mem.latched && perceived.cubes[mem.latched] && inBin(perceived.cubes[mem.latched], perceived.bins[mem.latched])) {
        mem.ref = { ...perceived.bins[mem.latched] }; // placed: its bin becomes the reference for the next choice
        mem.latched = null;
      }
      const task = pickTask(im, plan, perceived.bins, theta, mem);
      if (task) Object.assign(mem, { latched: task.color, arm: task.arm });
      const ref = [];
      let phase = null;
      for (let h = 0; h < ACTION_HORIZON; h++) {
        const p = imagineStep(im, plan, perceived.bins, 1 / CONTROL_HZ, theta, mem);
        if (h === 0) phase = p;
        ref.push(R().toAction43(im.q, im.grip));
      }
      const { action, trace } = denoise(ref, rnd, residual, error);
      const latencyMs = (globalThis.performance || Date).now() - t0;
      return { action, ...splitByPart(action), meta: { plan, task, phase, trace, latencyMs } };
    }
    return { getAction, get_action: getAction, modelCard: MODEL_CARD, theta };
  }

  CR.groot = { H, CONTROL_HZ, createPerception, ACTION_HORIZON, EXEC_STEPS, DENOISE_STEPS, MODEL_CARD, parseInstruction, createPolicy };
  if (typeof module !== 'undefined') module.exports = CR;
})();
