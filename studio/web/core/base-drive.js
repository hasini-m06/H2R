// Keyboard base drive for the simulated G1: moves the robot's body across the floor, in the robot's own frame.
// W forward (+z), S back, A left (+x), D right. It is a plain translation, not a walking or balance controller:
// the legs are not animated and nothing here keeps the robot upright. The sort physics and the policy use the
// fixed table frame, so a run is allowed only with the base at its start position (press R to return it).
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const SPEED = 0.35; // m/s, slow enough to watch
  const LIMIT = 1.0; // m from the start position on each axis, inside the floor
  // key code -> direction in the robot frame: [x (robot's left), z (forward)]
  const KEYS = { KeyW: [0, 1], KeyS: [0, -1], KeyA: [1, 0], KeyD: [-1, 0] };
  const RESET_KEY = 'KeyR';

  const clamp = (v) => Math.max(-LIMIT, Math.min(LIMIT, v));
  // pos: {x, z} in metres from the start position; held: any iterable of key codes down right now; dt: seconds
  function step(pos, held, dt) {
    let dx = 0, dz = 0;
    for (const code of held) {
      const d = KEYS[code];
      if (d) { dx += d[0]; dz += d[1]; }
    }
    if (dx && dz) { const n = Math.SQRT1_2; dx *= n; dz *= n; } // diagonal is not faster
    return { x: clamp(pos.x + dx * SPEED * dt), z: clamp(pos.z + dz * SPEED * dt) };
  }
  const atHome = (pos) => Math.abs(pos.x) < 1e-9 && Math.abs(pos.z) < 1e-9;

  CR.baseDrive = { SPEED, LIMIT, KEYS, RESET_KEY, step, atHome };
  if (typeof module !== 'undefined') module.exports = CR;
})();
