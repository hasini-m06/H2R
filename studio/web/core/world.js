// CODE RED world: seeded table-top scene with 3 cubes and 3 bins; cube dynamics live in core/physics.js.
// Classic script: attaches to globalThis.CR in the browser, module.exports in Node.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined' && !CR.physics) require('./physics.js'); // browser pages load it by <script>

  const SIM_HZ = 60;
  const GRAVITY = 9.81;
  // Scaled to the Unitree G1's reach (shoulder at 1.06 m, ~0.45 m to the grasp point): see core/g1.js.
  const TABLE = { minX: -0.42, maxX: 0.42, minZ: 0.08, maxZ: 0.62, top: 0.75 }; // 19 cm behind the bins, so a cube toppling off a back rim stays on the table
  const CUBE = 0.05; // edge length (m)
  const BIN = { inner: 0.05, wall: 0.008, height: 0.06, floor: 0.008, z: 0.37, xs: [-0.16, 0, 0.16], xs4: [-0.24, -0.08, 0.08, 0.24] };
  const COLORS = ['red', 'blue', 'yellow']; // verified sort set; lime is visible only in the optional detection mode
  const OPTIONAL_COLORS = ['lime'];
  const SPAWN = { minX: -0.18, maxX: 0.18, minZ: 0.19, maxZ: 0.26, minGap: 0.09 };

  // mulberry32: tiny deterministic PRNG so every episode replays exactly from its seed.
  function rng(seed) {
    let a = seed >>> 0;
    const next = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const gauss = () => {
      const u = Math.max(next(), 1e-12);
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
    };
    return { next, gauss, range: (lo, hi) => lo + (hi - lo) * next() };
  }

  function shuffled(list, r) {
    const out = list.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(r.next() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }

  function spawnCubes(r, colors = COLORS) {
    const placed = [];
    for (const color of colors) {
      let p;
      do {
        p = { x: r.range(SPAWN.minX, SPAWN.maxX), y: TABLE.top + CUBE / 2, z: r.range(SPAWN.minZ, SPAWN.maxZ) };
      } while (placed.some((q) => Math.hypot(q.pos.x - p.x, q.pos.z - p.z) < SPAWN.minGap));
      placed.push({ color, pos: p, rot: { x: 0, y: 0, z: 0, w: 1 }, vel: [0, 0, 0], spin: [0, 0, 0], heldBy: null, resting: true });
    }
    return placed;
  }

  function makeWorld(seed, options = {}) {
    const r = rng(seed);
    const taskColors = options.includeFourthCube === true ? [...COLORS, ...OPTIONAL_COLORS] : COLORS;
    const binColors = shuffled(taskColors, r);
    const binXs = options.includeFourthCube === true ? BIN.xs4 : BIN.xs;
    const bins = binColors.map((color, i) => ({ color, x: binXs[i], z: BIN.z, ...(color === 'lime' ? { positionSource: 'seeded simulator bin' } : {}) }));
    const lime = options.layout?.cubes?.lime;
    const hasLimePosition = lime && Number.isFinite(lime.x) && Number.isFinite(lime.z);
    const simulatorFourthCube = options.includeFourthCube === true && !hasLimePosition;
    const cubes = spawnCubes(r);
    // Keep any supplied cube coordinate; otherwise add a clearly simulator-generated lime spawn.
    if (options.includeFourthCube === true && hasLimePosition) {
      cubes.push({ color: 'lime', pos: { x: lime.x, y: TABLE.top + CUBE / 2, z: lime.z }, rot: { x: 0, y: 0, z: 0, w: 1 }, vel: [0, 0, 0], spin: [0, 0, 0], heldBy: null, resting: true, targetStatus: 'Simulator target assigned' });
    }
    if (simulatorFourthCube) {
      const side = r.next() < 0.5 ? -1 : 1;
      const p = { x: side * r.range(0.28, 0.34), y: TABLE.top + CUBE / 2, z: r.range(SPAWN.minZ, SPAWN.maxZ) };
      cubes.push({ color: 'lime', pos: p, rot: { x: 0, y: 0, z: 0, w: 1 }, vel: [0, 0, 0], spin: [0, 0, 0], heldBy: null, resting: true, targetStatus: 'Simulator target assigned', positionSource: 'seeded simulator spawn' });
    }
    return { seed, t: 0, step: 0, cubes, bins, configuration: { include_fourth_cube: options.includeFourthCube === true, sort_colors: taskColors.slice(), verified_sort_colors: [...COLORS], ...(simulatorFourthCube ? { fourth_cube_status: 'simulator-generated cube and bin positions' } : {}) } };
  }

  const binFor = (world, color) => world.bins.find((b) => b.color === color);
  const inside = (p, bin, half) => Math.abs(p.x - bin.x) < half && Math.abs(p.z - bin.z) < half;

  // Advance cube rigid-body physics one fixed step (core/physics.js). Held cubes are positioned by the caller.
  function stepWorld(world, dt) {
    CR.physics.step(world, dt);
    world.t += dt;
    world.step += 1;
  }

  // Success is read from state: resting, not held, inside its own colour's bin, below the rim.
  function cubeInBin(world, cube) {
    const bin = binFor(world, cube.color);
    if (!bin) return false; // an object without a verified target cannot be scored as placed
    return !cube.heldBy && cube.resting && inside(cube.pos, bin, BIN.inner) && cube.pos.y < TABLE.top + BIN.height;
  }

  CR.world = { SIM_HZ, GRAVITY, TABLE, CUBE, BIN, SPAWN, COLORS, OPTIONAL_COLORS, rng, makeWorld, stepWorld, binFor, cubeInBin };
  if (typeof module !== 'undefined') module.exports = CR;
})();
