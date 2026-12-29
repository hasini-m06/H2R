// A judge's own cube layout: validated against the spawn zone, applied to a Studio episode, or exported as the
// layouts file isaac/sim/scene.py reads through DEMO_LAYOUTS. Web frame (x = robot's left, +), no flip.
// draft = { cubes: [[colour, x, z]], bins: [colour of each slot] }
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  if (typeof module !== 'undefined' && !CR.world) require('./world.js'); // browser pages load it by <script>
  const W = () => CR.world;
  const SEED = 30000; // the seed Isaac runs the exported layout as
  const EPS = 1e-4; // exported positions are rounded to this
  const FOURTH_SPAWN = { minX: -0.34, maxX: 0.34, minZ: W().SPAWN.minZ, maxZ: W().SPAWN.maxZ };
  const round = (v) => Math.round(v / EPS) / (1 / EPS);

  const taskColors = (includeFourthCube) => includeFourthCube ? [...W().COLORS, ...W().OPTIONAL_COLORS] : W().COLORS;
  const fromWorld = (world, includeFourthCube = false) => ({
    cubes: taskColors(includeFourthCube).map((color) => {
      const { pos } = world.cubes.find((c) => c.color === color);
      return [color, round(pos.x), round(pos.z)];
    }),
    bins: world.bins.map((b) => b.color),
  });

  // -> one message per violation; [] when the layout can be used.
  function validate(draft, includeFourthCube = false) {
    const S = W().SPAWN, out = [];
    const cubes = draft.cubes.map(([color, x, z]) => [color, round(x), round(z)]);
    for (const [color, x, z] of cubes) {
      const range = color === 'lime' && includeFourthCube ? FOURTH_SPAWN : S;
      if (!(x >= range.minX && x <= range.maxX)) out.push(`${color} cube: x ${x} is outside ${range.minX} to ${range.maxX}`);
      if (!(z >= range.minZ && z <= range.maxZ)) out.push(`${color} cube: z ${z} is outside ${range.minZ} to ${range.maxZ}`);
      if (color === 'lime' && includeFourthCube && Math.abs(x) < 0.26) out.push('lime cube: keep x at least 0.26 m from centre so it stays clear of the three-cube spawn area');
    }
    cubes.forEach(([a, x, z], i) => {
      for (const [b, x2, z2] of cubes.slice(i + 1)) {
        const d = Math.hypot(x - x2, z - z2);
        if (d < S.minGap - EPS) out.push(`${a} and ${b} cubes are ${d.toFixed(3)} m apart; they need at least ${S.minGap} m`);
      }
    });
    for (const color of taskColors(includeFourthCube)) {
      const n = draft.bins.filter((c) => c === color).length;
      if (n !== 1) out.push(`bins: ${color} is used ${n} times; use each colour exactly once`);
    }
    return out;
  }

  // Shape of core/runner.js opts.layout.
  const toRunner = (draft) => ({
    cubes: Object.fromEntries(draft.cubes.map(([color, x, z]) => [color, { x: round(x), z: round(z) }])),
    bins: draft.bins.slice(),
  });

  function toFile(draft, includeFourthCube = false) {
    const bad = validate(draft, includeFourthCube);
    if (bad.length) throw new Error(bad.join('; '));
    return {
      layouts: {
        [SEED]: {
          cubes: draft.cubes.map(([color, x, z]) => [color, round(x), round(z)]),
          bins: draft.bins.map((color, i) => [color, (includeFourthCube ? W().BIN.xs4 : W().BIN.xs)[i], W().BIN.z]),
          pick_order: taskColors(includeFourthCube),
          judge: true,
        },
      },
    };
  }

  CR.layout = { SEED, fromWorld, validate, toRunner, toFile };
  if (typeof module !== 'undefined') module.exports = CR;
})();
