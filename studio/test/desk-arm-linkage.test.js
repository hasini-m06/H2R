// Desk arm linkage: the rods must stay rigid, the gripper level and the wrist where robot-arm/ik.py puts it.
const test = require('node:test');
const assert = require('node:assert/strict');
const THREE = require('three');
const { LINKS, points, clawOpening } = require('../web/core/desk-arm-linkage.js').deskArmLinkage;

const ARM = { upper_mm: 80, fore_mm: 80, pivot_mm: 60 };
// [shoulder, elbow, horizontal, height] printed by ik.reach() in the Python project
const IK_REACH = [[90, 45, 136.5685, -56.5685], [90, 90, 160, 0], [135, 90, 136.5685, 56.5685], [150, 60, 109.282, 29.282], [180, 45, 56.5685, 23.4315], [180, 135, 56.5685, 136.5685], [120, 100, 148.0667, 53.8919]];
const near = (a, b, tolerance = 1e-9) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not ${b}`);
const gap = (p, a, b) => Math.hypot(p[a].x - p[b].x, p[a].y - p[b].y);

function eachPose(check) {
  for (let shoulder = 90; shoulder <= 180; shoulder += 3) for (let elbow = 45; elbow <= 135; elbow += 3) check(points({ shoulder, elbow }, ARM), shoulder, elbow);
}

test('the wrist is where the Python forward kinematics puts it', () => {
  for (const [shoulder, elbow, x, y] of IK_REACH) {
    const { wrist } = points({ shoulder, elbow }, ARM);
    near(wrist.x, x, 1e-3);
    near(wrist.y, y, 1e-3);
  }
});

test('every link, rod and plate edge keeps its length in every pose, and nothing is NaN', () => {
  const rigid = [...Object.values(LINKS), ['tail', 'elbow'], ['tail', 'wrist'], ['shoulder', 'stub'], ['elbow', 'triangleRear'], ['elbow', 'triangleTop'], ['triangleRear', 'triangleTop'], ['wrist', 'bracket']];
  const first = points({ shoulder: 135, elbow: 90 }, ARM);
  near(gap(first, 'shoulder', 'elbow'), 80);
  near(gap(first, 'elbow', 'wrist'), 80);
  eachPose((p) => {
    for (const { x, y } of Object.values(p)) assert.ok(Number.isFinite(x) && Number.isFinite(y));
    for (const [a, b] of rigid) near(gap(p, a, b), gap(first, a, b));
  });
});

test('the gripper bracket and elbow triangle stay level in every pose', () => {
  eachPose((p) => {
    near(p.bracket.x, p.wrist.x);
    near(p.bracket.y - p.wrist.y, 30);
    near(p.triangleRear.x - p.elbow.x, p.stub.x);
    near(p.triangleRear.y - p.elbow.y, p.stub.y);
  });
});

test('the elbow crank alone sets the forearm angle against the table', () => {
  eachPose((p, shoulder, elbow) => {
    const down = (a, b) => (Math.atan2(p[b].x - p[a].x, p[a].y - p[b].y) * 180) / Math.PI;
    near(down('crankPin', 'shoulder'), elbow, 1e-6);
    near(down('elbow', 'wrist'), elbow, 1e-6);
  });
});

test('the claw closes at 0, is widest at 90 and only opens in between', () => {
  near(clawOpening(0).gap_mm, 0.4);
  near(clawOpening(90).gap_mm, 2 * (9 + (42 - 8.8) * Math.SQRT1_2));
  assert.equal(clawOpening(90).tilt_deg, 45);
  for (let g = 1; g <= 90; g++) assert.ok(clawOpening(g).gap_mm > clawOpening(g - 1).gap_mm);
});

test('the 3D model follows the linkage, turns right for + base and reuses its geometry', async () => {
  const { createDeskArm } = await import('../web/ui/desk-arm-model.js');
  const model = createDeskArm(THREE, ARM);
  const geometries = () => { const ids = []; model.group.traverse((o) => { if (o.geometry) ids.push(o.geometry.uuid); }); return ids; };
  const before = geometries();
  const GRIP = 66; // mm from wrist to finger pads
  for (const [shoulder, elbow, x, y] of IK_REACH) {
    model.setPose({ base: 45, shoulder, elbow, gripper: 90 });
    const tip = model.tip(), side = ((x + GRIP) / 1000) * Math.SQRT1_2;
    near(tip.x, -side, 1e-5);
    near(tip.z, side, 1e-5);
    near(tip.y, (ARM.pivot_mm + y - 3.6) / 1000, 1e-5);
  }
  assert.deepEqual(geometries(), before);
  model.group.traverse((o) => { if (o.isMesh) assert.ok(o.castShadow && o.receiveShadow && !o.geometry.attributes.position.array.some(Number.isNaN)); });
});
