// Robot-hand side of the cube physics: a friction-limited spring grasp.
// Held cube: the runner sets cube.grip = { target: {x,y,z}, vel: [vx,vy,vz], strength, rot } every step; the spring
// pulls the (dynamic) cube to target + vel*t, critically damped, but its force is capped at mu * grip force
// (grip force scales with finger closure `strength`), so a hard enough pull makes the cube slip out.
// Classic script: loaded after physics.js (it extends CR.physics).
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const { add, sub, scale, len } = CR.physics.math;

  const HOLD_W = 70; // rad/s: spring natural frequency; sag under gravity = g / w^2 = 2 mm
  const HOLD_ANG_W = 40; // rad/s: the cube's orientation spring
  const GRIP_MU = 0.9; // rubberised fingertip friction
  const GRIP_FORCE = 2.5; // N of normal force at full closure
  const SLIP_DIST = 0.02; // m: a cube this far from where the hand holds it has slipped out

  const qmul = (a, b) => ({
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  });

  // Angular acceleration of a critically damped spring from orientation q toward the grasp orientation qt.
  function orientationAccel(q, qt, spin) {
    const e = qmul(qt, { x: -q.x, y: -q.y, z: -q.z, w: q.w }), s = e.w < 0 ? -2 : 2; // shortest rotation
    const k = HOLD_ANG_W * HOLD_ANG_W * s, d = 2 * HOLD_ANG_W;
    return [k * e.x - d * spin[0], k * e.y - d * spin[1], k * e.z - d * spin[2]];
  }

  // Add one substep (h seconds, `elapsed` since the step began) of grip spring force and torque to a dynamic cube body.
  function applyGrip(a, h, elapsed) {
    const c = a.c, g = c.grip, t = [g.target.x + g.vel[0] * elapsed, g.target.y + g.vel[1] * elapsed, g.target.z + g.vel[2] * elapsed];
    let acc = add(scale(sub(t, a.x), HOLD_W * HOLD_W), scale(sub(g.vel, c.vel), 2 * HOLD_W)); // per unit mass
    const cap = (GRIP_MU * GRIP_FORCE * g.strength) / CR.physics.MASS, m = len(acc);
    if (m > cap) acc = scale(acc, cap / m);
    c.vel = add(c.vel, scale(acc, h));
    c.spin = add(c.spin, scale(orientationAccel(c.rot, g.rot, c.spin), h));
  }

  // Hand a robot- or user-held cube back to free physics; it keeps its current velocity.
  function letGo(cube) {
    cube.leaving = cube.grip ? cube.heldBy : null; // no contact with that robot hand until the cube is out of its fingers
    cube.heldBy = null;
    cube.grip = null;
    cube.resting = false;
    cube.calm = 0;
  }

  CR.grasp = { HOLD_W, GRIP_MU, GRIP_FORCE, SLIP_DIST, applyGrip, letGo };
  if (typeof module !== 'undefined') module.exports = CR;
})();
