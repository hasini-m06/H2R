// Desk arm side view: where every joint of the MeArm-style linkage is for a shoulder and elbow angle.
// Two sets of parallelograms do the work of the missing servos:
//   elbow: servo crank + rod turn the forearm's tail, so the forearm keeps its angle to the table;
//   level: body stub -> elbow triangle -> wrist bracket, so the gripper never tilts.
// Angles in degrees from straight down (90 = level), mm, x forward and y up from the shoulder pivot.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  // Read off the kit photos, not measured. They shape the rods only; the wrist does not depend on them.
  const CRANK_MM = 35;
  const STUB = { x: -25, y: 25 }; // up and back: never in line with the upper arm (90..180)
  const BRACKET = { x: 0, y: 30 }; // straight up: never in line with the forearm (45..135)

  // Moving parts as [from, to] joint names. Each keeps its length and is drawn as one stiff link.
  const LINKS = {
    upper: ['shoulder', 'elbow'],
    fore: ['elbow', 'wrist'],
    crank: ['shoulder', 'crankPin'],
    crankRod: ['crankPin', 'tail'],
    levelRodRear: ['stub', 'triangleRear'],
    levelRodFront: ['triangleTop', 'bracket'],
  };

  // The geared claw in mm, seen from above. Guessed from photos: measure the kit's fingers before trusting a grip.
  // finger: [ahead of its gear, outwards from its gear]; the straight part between padFrom and padTo is the pad.
  const CLAW = {
    gearX: 24, pitch: 9, teeth: 12, y: -3.6, // gears ahead of the wrist, half their spacing, fingers below the wrist
    swing: 0.5, // finger degrees per gripper degree: 45 each side at gripper = 90
    finger: [[0, -5], [16, 3], [30, -8.8], [50, -8.8], [50, -6], [34, 6], [18, 11], [0, 5]],
    padFrom: 30, padTo: 50, padInner: -8.8, padWidth: 2.8, // pads are as wide (up-down) as the acrylic is thick
    gripX: 24 + 42, // the point the model reports as its tip, ahead of the wrist
  };

  // Gap between the pads at the grip point, and how far each pad is turned out from parallel.
  function clawOpening(gripper) {
    const tilt = gripper * CLAW.swing, a = (tilt * Math.PI) / 180;
    const out = (CLAW.gripX - CLAW.gearX) * Math.sin(a) + CLAW.padInner * Math.cos(a);
    return { gap_mm: 2 * (CLAW.pitch + out), tilt_deg: tilt };
  }

  const add = (p, q, k = 1) => ({ x: p.x + k * q.x, y: p.y + k * q.y });
  const along = (degrees) => ({ x: Math.sin((degrees * Math.PI) / 180), y: -Math.cos((degrees * Math.PI) / 180) });

  function points({ shoulder, elbow }, arm) {
    const pivot = { x: 0, y: 0 }, fore = along(elbow);
    const elbowPin = add(pivot, along(shoulder), arm.upper_mm);
    const wrist = add(elbowPin, fore, arm.fore_mm);
    return {
      shoulder: pivot, elbow: elbowPin, wrist,
      crankPin: add(pivot, fore, -CRANK_MM), tail: add(elbowPin, fore, -CRANK_MM),
      stub: add(pivot, STUB), triangleRear: add(elbowPin, STUB),
      triangleTop: add(elbowPin, BRACKET), bracket: add(wrist, BRACKET),
    };
  }

  CR.deskArmLinkage = { LINKS, CLAW, points, clawOpening };
  if (typeof module !== 'undefined') module.exports = CR;
})();
