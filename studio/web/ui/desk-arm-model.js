// 3D model of the MeArm-style acrylic desk arm. Drawn from the kit's photos, not from CAD files.
// Built once in millimetres; setPose moves the parts and bends the servo leads.
// Joint positions and claw sizes come from core/desk-arm-linkage.js.
//
// Inside the turntable: x forward, y up, z towards the operator's right. Every plate has its own lane
// along z, as in the real stack of acrylic, so links slide past each other:
//   -23 crank  -20 crank rod  -17 forearm  -14 upper arm | 14 forearm  17 upper arm  20 triangle, bracket  23 level rods
// The side plates close the stack at +-28.5 and carry their servos on the outside.
import { mergeGeometries, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

const ACRYLIC = 2.8, FACE = ACRYLIC / 2; // a little under 3 mm so touching plates do not flicker
const CHAMFER = 0.35;
const SIDE = 28.5; // side plate lane
const CREASE = Math.PI / 6; // same as viewer.js: rounded ends look round, cut edges stay sharp
const PIVOT_COLOUR = { shoulder: 0x00a0ff, elbow: 0x00dc00, gripper: 0xff7800 }; // same as the marks on the user's own arm
const DECK = 23.5, FLOOR = 33.5; // heights of the plate over the base servo and of the turning plate
const SERVO_LEAD = { x: 6.8, y: -15 }; // where the lead leaves a servo, in the servo's own frame
const LEAD_LANE = -10; // the claw's lead runs between the arms, clear of every link
const CLIP = { fore: 35, upper: 54, lift: 8 }; // cable ties: distance along each link, lead height above its centre line
const PLUG = { x: -84, y: 4.3, z: { elbow: -24, claw: -8, base: 8, shoulder: 24 } }; // lead ends on the base plate
const WIRES = [0x5a2f14, 0xc01818, 0xff8a1e]; // ground, 5 V, signal

export function createDeskArm(THREE, arm) {
  const { LINKS, CLAW, points } = globalThis.CR.deskArmLinkage;
  const pivotY = arm.pivot_mm;

  // Black plastic shows little but its reflections: glossier than this, the flat plates mirror the lamps and turn white.
  const acrylic = new THREE.MeshPhysicalMaterial({ color: 0x0f1113, roughness: 0.4, specularIntensity: 0.45, envMapIntensity: 0.5 });
  const servoBlue = new THREE.MeshPhysicalMaterial({ color: 0x0b2f86, roughness: 0.4, specularIntensity: 0.5, envMapIntensity: 0.6 });
  const steel = new THREE.MeshStandardMaterial({ color: 0xb4b9be, roughness: 0.3, metalness: 0.9 });
  const nylon = new THREE.MeshStandardMaterial({ color: 0xe8e8e4, roughness: 0.6 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x0b0b0c, roughness: 0.8 });
  const wire = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55 });
  // Mostly glow and no tone mapping, so a joint stays close to the colour of its mark in sun and in shadow.
  const marker = (c) => new THREE.MeshStandardMaterial({ color: new THREE.Color(c).multiplyScalar(0.25), emissive: c, emissiveIntensity: 0.6, roughness: 0.8, toneMapped: false });
  const blue = marker(PIVOT_COLOUR.shoulder), green = marker(PIVOT_COLOUR.elbow), orange = marker(PIVOT_COLOUR.gripper);

  const { node, mesh, box, pin, bake } = createParts(THREE);
  // Acrylic sheet cut to `shape`, centred on z, with its edges broken like a laser-cut part.
  const sheet = (parent, shape, z, material = acrylic) => {
    const g = new THREE.ExtrudeGeometry(shape, { depth: ACRYLIC - 2 * CHAMFER, bevelThickness: CHAMFER, bevelSize: CHAMFER, bevelOffset: -CHAMFER, bevelSegments: 1, curveSegments: 6 });
    return mesh(parent, toCreasedNormals(g.translate(0, 0, CHAMFER - FACE), CREASE), material, 0, 0, z);
  };
  // Horizontal sheet: shape x stays forward, shape y becomes operator's right.
  const flat = (parent, shape, y, material) => {
    const m = sheet(parent, shape, 0, material);
    m.rotation.x = Math.PI / 2;
    m.position.y = y;
    return m;
  };
  // M3 cap screw: its head sits on the face at (x, y, z) and looks along +z before turning. A length adds shank and lock nut.
  function screw(parent, x, y, z, { length = 0, rx = 0, ry = 0 } = {}) {
    const s = node(parent, x, y, z);
    s.rotation.set(rx, ry, 0);
    pin(s, 0, 0, 0, 2.2, 2.7, steel, 16);
    pin(s, 0, 0, 2.1, 2.23, 1.4, dark, 6); // hex socket
    if (!length) return;
    pin(s, 0, 0, -length - 2.8, 0, 1.5, steel, 8);
    pin(s, 0, 0, -length - 1.8, -length, 3.1, steel, 6);
    pin(s, 0, 0, -length - 2.5, -length - 1.8, 2.3, nylon, 12);
  }
  // Through a stack of plates, from the outer face at z0 to the inner face at z1.
  const bolt = (parent, x, y, z0, z1) => screw(parent, x, y, z0, { length: Math.abs(z0 - z1), ry: z0 < z1 ? Math.PI : 0 });

  const path = (dots) => new THREE.Path(dots.map(([x, y]) => new THREE.Vector2(x, y)));
  const slot = (x, y, w, h) => path([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]]);
  const hole = (x, y, r) => new THREE.Path().absarc(x, y, r, 0, 2 * Math.PI);
  const cut = (shape, ...holes) => { shape.holes.push(...holes); return shape; };
  // Slot for a screw with side pockets for its nut: how laser-cut plates are bolted at right angles.
  const nutSlot = (x, y) => path([[-1.7, -4], [1.7, -4], [1.7, -1.3], [3.3, -1.3], [3.3, 1.3], [1.7, 1.3], [1.7, 4], [-1.7, 4], [-1.7, 1.3], [-3.3, 1.3], [-3.3, -1.3], [-1.7, -1.3]].map(([dx, dy]) => [x + dx, y + dy]));
  const bar = (length, r0 = 5, r1 = r0) => outline(THREE, [[0, 0, r0], [length, 0, r1]]);
  const plate = (x0, x1, y0, y1, r) => outline(THREE, [[x0 + r, y0 + r, r], [x1 - r, y0 + r, r], [x1 - r, y1 - r, r], [x0 + r, y1 - r, r]]);

  // Micro servo: origin where its shaft leaves the mounting face, shaft along +y, body towards -x.
  function servo(parent, x, y, z, rx, ry) {
    const s = node(parent, x, y, z);
    s.rotation.set(rx, ry, 0);
    const cylinder = (r, y0, y1, sides, material, cx = 0) => mesh(s, new THREE.CylinderGeometry(r, r, y1 - y0, sides), material, cx, (y0 + y1) / 2, 0);
    box(s, 23, 16.2, 12.2, servoBlue, -5.6, -5.4 + 1.3, 0);
    box(s, 22.6, 0.4, 11.8, dark, -5.6, -12.4, 0); // seam of the bottom cover
    box(s, 23, 5.85, 12.2, servoBlue, -5.6, -15.5, 0);
    box(s, 32.4, 2.4, 12.2, servoBlue, -5.6, -1.3, 0);
    cylinder(5.8, 4, 8, 24, servoBlue);
    cylinder(2.8, 4, 7.4, 16, servoBlue, -6.8);
    cylinder(2.3, 8, 10.4, 12, steel); // output spline
    for (const dx of [-19.4, 8.2]) screw(s, dx, -2.5, 0, { rx: Math.PI / 2 });
    for (const side of [1, -1]) { // maker's label on both long faces
      box(s, 15, 7, 0.1, nylon, -5.6, -7.3, side * 6.13);
      box(s, 15, 1.8, 0.1, dark, -5.6, -5.2, side * 6.16);
      for (const [w, dy] of [[11, -8], [8, -9.4]]) box(s, w, 0.5, 0.1, dark, -6.6, dy, side * 6.16);
    }
    box(s, 2, 2.6, 4.6, dark, SERVO_LEAD.x - 0.8, SERVO_LEAD.y, 0); // strain relief
  }
  // One-armed servo horn lying on the link it turns, between z0 (link) and z1 (servo).
  function horn(parent, length, z0, z1) {
    const up = Math.sign(z1 - z0), g = new THREE.ExtrudeGeometry(bar(length, 3.6, 2), { depth: 1.3, bevelEnabled: false });
    mesh(parent, g, nylon, 0, 0, up > 0 ? z0 : z0 - 1.3);
    pin(parent, 0, 0, z0, z1, 3.6, nylon);
    for (const x of [length - 5, length - 1]) pin(parent, x, 0, z0, z0 + up * 1.36, 0.6, dark, 8);
  }

  const group = new THREE.Group();
  const mm = node(group);
  mm.scale.setScalar(0.001);
  const turntable = node(mm); // base plate goes in `fixed`: it does not turn
  const fixed = node(mm);
  fixed.rotation.y = -Math.PI / 2;

  const body = node(turntable, 0, pivotY, 0); // origin = shoulder pivot, like points()
  const parts = Object.fromEntries(Object.keys(LINKS).map((name) => [name, node(body)]));
  const triangle = node(body), hand = node(body);
  const rest = points({ shoulder: 135, elbow: 90 }, arm);
  const span = ([a, b]) => Math.hypot(rest[b].x - rest[a].x, rest[b].y - rest[a].y);
  const from = (a, b) => [rest[b].x - rest[a].x, rest[b].y - rest[a].y];
  buildBase();
  buildColumn();
  buildLinks();
  const fingers = buildHand();
  bake(group, [fixed, turntable, ...Object.values(parts), triangle, hand, ...fingers.map((f) => f.finger)]);
  const leads = { shoulder: lead(24), elbow: lead(24), claw: lead(60), base: lead(20) };
  leads.base([[-SERVO_LEAD.x, 22 + SERVO_LEAD.y, 0], [-15, 6, 0], [-32, 7, 2], ...plugEnd('base')], 0);

  function buildBase() {
    const board = cut(plate(-105, 42, -45, 45, 6), path([[28, 0], [0, 28], [-28, 0], [0, -28]]));
    flat(fixed, cut(board, ...[[-97, 37], [-97, -37], [-52, 37], [-52, -37]].map(([x, y]) => hole(x, y, 1.7))), FACE);
    flat(fixed, plate(-27, 27, -27, 27, 3), DECK);
    for (const x of [-21, 21]) for (const z of [-21, 21]) {
      const standoff = new THREE.CylinderGeometry(2.8, 2.8, DECK - FACE - ACRYLIC, 6);
      mesh(fixed, standoff, steel, x, (DECK - FACE + ACRYLIC) / 2, z);
      screw(fixed, x, DECK + FACE, z, { rx: -Math.PI / 2 });
    }
    servo(fixed, 0, DECK - FACE - 0.1, 0, 0, Math.PI);
    mesh(fixed, new THREE.CylinderGeometry(9, 9, 1.6, 28), nylon, 0, 31.2, 0); // round horn under the turntable
    for (const z of Object.values(PLUG.z)) {
      box(fixed, 14, 2.6, 7.8, dark, PLUG.x - 7, PLUG.y, z);
      for (const dz of [-2.5, 0, 2.5]) box(fixed, 3, 0.1, 1, steel, PLUG.x - 9, PLUG.y + 1.31, z + dz);
    }
  }

  function buildColumn() {
    const tabs = [-9, 17], nutX = 4, crossX = 24, crossY = 42; // where the side plates meet the floor and the front plate
    const floorSlots = [-SIDE, SIDE].flatMap((z) => tabs.map((x) => slot(x, z, 8.5, ACRYLIC + 0.5)));
    // Its back edge stops short of the crank, which swings down behind it when the forearm rises.
    flat(turntable, cut(plate(-17, 31, -33, 33, 3), ...floorSlots), FLOOR);
    const [stubX, stubY] = from('shoulder', 'stub'), top = pivotY + 10, low = FLOOR + FACE + 3;
    const cuts = () => [slot(crossX, crossY, ACRYLIC + 0.5, 7), nutSlot(nutX, low + 4.5), slot(5.6, pivotY, 23.6, 12.8)];
    sheet(turntable, cut(outline(THREE, [[-22, low, 3], [27, low, 3], [27, top, 3], [stubX, pivotY + stubY, 5]]), ...cuts()), SIDE);
    sheet(turntable, cut(outline(THREE, [[-15, low, 3], [27, low, 3], [27, top, 3], [-15, top, 3]]), ...cuts()), -SIDE);
    box(turntable, ACRYLIC, 13, 2 * (SIDE - FACE), acrylic, crossX, crossY, 0); // front plate
    box(turntable, ACRYLIC, 6.6, 2 * (SIDE + FACE) + 0.4, acrylic, crossX, crossY, 0); // its tabs
    for (const side of [1, -1]) {
      const face = side * (SIDE + FACE + 0.1);
      for (const x of tabs) box(turntable, 8, ACRYLIC + 0.8, ACRYLIC, acrylic, x, FLOOR - 0.2, side * SIDE);
      screw(turntable, nutX, FLOOR - FACE, side * SIDE, { rx: Math.PI / 2 });
      mesh(turntable, new THREE.CylinderGeometry(1.5, 1.5, 13, 8), steel, nutX, FLOOR + 5, side * SIDE);
      mesh(turntable, new THREE.CylinderGeometry(3.1, 3.1, 2.3, 6), steel, nutX, low + 4.5, side * SIDE);
      servo(turntable, 0, pivotY, face, -side * Math.PI / 2, Math.PI); // shafts point inwards, bodies forward
      pin(turntable, 0, pivotY, side * 47, side * 49.5, 5, blue);
    }
    bolt(turntable, stubX, pivotY + stubY, SIDE + FACE, 23 - FACE);
    pin(turntable, stubX, pivotY + stubY, 23 + FACE, SIDE - FACE, 3, nylon); // spacer
  }

  function buildLinks() {
    const { upper, fore, crank, crankRod, levelRodRear, levelRodFront } = parts;
    const braceX = 36;
    for (const z of [-14, 17]) sheet(upper, cut(bar(span(LINKS.upper), 6), slot(braceX, 0, 7.4, ACRYLIC + 0.5), hole(18, 0, 1.6), hole(62, 0, 1.6)), z);
    box(upper, 14, ACRYLIC, 28 - 0.2, acrylic, braceX, 0, 1.5); // cross brace between the arms
    box(upper, 7, ACRYLIC, 34.4, acrylic, braceX, 0, 1.5); // its tabs
    pin(upper, 0, 0, -12, 15, 6, blue);
    horn(upper, 17, 17 + FACE, 21.4);
    pin(upper, 0, 0, -22, -15, 1.5, steel);

    const tail = span(['elbow', 'tail']), wrist = span(LINKS.fore);
    // the driven forearm is one lever: tail, elbow and wrist
    sheet(fore, cut(outline(THREE, [[-tail, 0, 4.5], [0, 0, 6]])), -17);
    sheet(fore, cut(bar(wrist, 6, 5), hole(22, 0, 1.6), hole(56, 0, 1.6)), -17);
    sheet(fore, cut(bar(wrist, 6, 5), slot(24, 0, 8, 3), slot(54, 0, 8, 3)), 14);
    pin(fore, 0, 0, -12, 12, 6, green);
    pin(fore, 0, 0, -21, -18.5, 5.5, green);
    pin(fore, 0, 0, 20 + FACE, 26, 5.5, green);
    bolt(fore, -tail, 0, -20 - FACE, -17 + FACE);
    bolt(fore, wrist, 0, 20 + FACE, -17 - FACE);
    pin(fore, wrist, 0, 14 + FACE, 20 - FACE, 3, nylon);

    sheet(crank, bar(span(LINKS.crank), 7.5, 4.5), -23);
    horn(crank, 13, -23 + FACE, -20.2);
    bolt(crank, span(LINKS.crank), 0, -23 - FACE, -20 + FACE);
    sheet(crankRod, bar(span(LINKS.crankRod), 4), -20);
    sheet(levelRodRear, bar(span(LINKS.levelRodRear), 4), 23);
    sheet(levelRodFront, bar(span(LINKS.levelRodFront), 4), 23);

    const rear = from('elbow', 'triangleRear'), front = from('elbow', 'triangleTop');
    sheet(triangle, cut(outline(THREE, [[0, 0, 6], [...rear, 4.5], [...front, 4.5]]), hole(-8, 17, 2.5)), 20);
    for (const p of [rear, front]) bolt(triangle, ...p, 23 + FACE, 20 - FACE);

    tie(fore, CLIP.fore, -18.7);
    tie(upper, CLIP.upper, -15.7);
  }

  // Cable tie around a link and the claw's lead, from the link's outer face at z0.
  function tie(parent, x, z0) {
    const z1 = LEAD_LANE + 2.6, y0 = -6.4, y1 = CLIP.lift + 1.6;
    for (const z of [z0, z1]) box(parent, 2, y1 - y0, 0.5, dark, x, (y0 + y1) / 2, z);
    for (const y of [y0, y1]) box(parent, 2, 0.5, z1 - z0 + 0.5, dark, x, y, (z0 + z1) / 2);
  }

  function buildHand() {
    const top = from('wrist', 'bracket'), { gearX, pitch } = CLAW;
    sheet(hand, cut(outline(THREE, [[0, 0, 5], [...top, 4.5], [14, 0, 5]]), hole(4, 13, 2.5)), 20);
    bolt(hand, ...top, 23 + FACE, 20 - FACE);
    sheet(hand, outline(THREE, [[0, 0, 5], [14, 0, 5]]), -14);
    // The palm carries the servo on its left and leaves the meshing gears open to view on its right.
    const round = Array.from({ length: 9 }, (_, i) => [gearX + 4.5 * Math.sin((i * Math.PI) / 8), pitch - 4.5 * Math.cos((i * Math.PI) / 8)]);
    const palm = new THREE.Shape(path([[6, -17.6], [34, -17.6], [34, -2.8], [18, -2.8], [18, 4.5], ...round, [18, 13.5], [18, 23.6], [6, 23.6]]).getPoints());
    flat(hand, cut(palm, slot(12.6, 20, 9, ACRYLIC + 0.5), slot(12.6, -14, 9, ACRYLIC + 0.5)), 0);
    servo(hand, gearX, FACE + 0.1, -pitch, Math.PI, 0); // drives the left finger; the gears turn the right one
    screw(hand, gearX, FACE, pitch, { rx: -Math.PI / 2 });
    return [1, -1].map((side) => {
      const finger = node(hand, gearX, CLAW.y, side * pitch);
      flat(finger, gear(THREE, CLAW, side < 0), 0, orange);
      flat(finger, new THREE.Shape(CLAW.finger.map(([x, out]) => new THREE.Vector2(x, side * out))), 0, orange);
      screw(finger, 0, -FACE, 0, { rx: Math.PI / 2 });
      return { finger, side };
    });
  }

  // Three-wire servo lead in the frame of the base plate. Returns bend(knots, base): run it smoothly through
  // [x, y, z] knots, the flat of the lead turning from the turntable's angle to the plug's.
  function lead(rings) {
    const SIDES = 5, R = 0.65, PITCH = 1.3, wires = WIRES.length, count = rings * wires * SIDES;
    const position = new Float32Array(count * 3), normal = new Float32Array(count * 3), color = new Float32Array(count * 3), index = [];
    const at = (ring, w, k) => (ring * wires + w) * SIDES + (k % SIDES);
    WIRES.forEach((hex, w) => {
      const c = new THREE.Color(hex);
      for (let ring = 0; ring < rings; ring++) for (let k = 0; k < SIDES; k++) {
        c.toArray(color, at(ring, w, k) * 3);
        if (ring) index.push(at(ring - 1, w, k), at(ring, w, k), at(ring - 1, w, k + 1), at(ring, w, k), at(ring, w, k + 1), at(ring - 1, w, k + 1));
      }
    });
    const g = new THREE.BufferGeometry().setIndex(index);
    for (const [name, array] of Object.entries({ position, normal, color })) g.setAttribute(name, new THREE.BufferAttribute(array, 3));
    mesh(fixed, g, wire).frustumCulled = false; // its bounds change with every pose
    const ring = Array.from({ length: SIDES }, (_, k) => [Math.cos((k / SIDES) * 2 * Math.PI), Math.sin((k / SIDES) * 2 * Math.PI)]);
    const p = [0, 0, 0], t = [0, 0, 0];

    return (knots, base) => {
      let o = 0;
      for (let i = 0; i < rings; i++) {
        const u = (i / (rings - 1)) * (knots.length - 1), k = Math.min(Math.floor(u), knots.length - 2), f = u - k;
        const b = knots[k], c = knots[k + 1], a = knots[k - 1] || b, d = knots[k + 2] || c;
        for (let j = 0; j < 3; j++) { // Catmull-Rom point and direction
          const q1 = (c[j] - a[j]) / 2, q2 = a[j] - 2.5 * b[j] + 2 * c[j] - d[j] / 2, q3 = (d[j] - a[j]) / 2 + 1.5 * (b[j] - c[j]);
          p[j] = b[j] + f * (q1 + f * (q2 + f * q3));
          t[j] = q1 + f * (2 * q2 + 3 * f * q3);
        }
        p[1] = Math.max(p[1], ACRYLIC + R + 0.1); // leads lie on the base plate, not in it
        const long = Math.hypot(...t), tx = t[0] / long, ty = t[1] / long, tz = t[2] / long;
        const turn = base * (1 - i / (rings - 1)), sx = -Math.sin(turn), sz = Math.cos(turn), along = sx * tx + sz * tz;
        let lx = sx - along * tx, ly = -along * ty, lz = sz - along * tz; // across the lead
        const wide = Math.hypot(lx, ly, lz);
        lx /= wide; ly /= wide; lz /= wide;
        const nx = ty * lz - tz * ly, ny = tz * lx - tx * lz, nz = tx * ly - ty * lx;
        for (let w = 0; w < wires; w++) for (const [cos, sin] of ring) {
          const x = cos * lx + sin * nx, y = cos * ly + sin * ny, z = cos * lz + sin * nz, off = (w - 1) * PITCH;
          normal[o] = x; position[o++] = p[0] + off * lx + R * x;
          normal[o] = y; position[o++] = p[1] + off * ly + R * y;
          normal[o] = z; position[o++] = p[2] + off * lz + R * z;
        }
      }
      g.attributes.position.needsUpdate = g.attributes.normal.needsUpdate = true;
    };
  }

  function plugEnd(name) {
    return [[PLUG.x + 22, PLUG.y + 3, PLUG.z[name]], [PLUG.x + 10, PLUG.y, PLUG.z[name]], [PLUG.x, PLUG.y, PLUG.z[name]]];
  }

  // Middle of a lead `length` mm long between two points: what does not fit in the straight line bows out along `dir`.
  function bow(a, b, length, dir, most = Infinity) {
    const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]), out = Math.min(most, Math.sqrt(Math.max(0, length * length - d * d)) / 2);
    return a.map((v, i) => (v + b[i]) / 2 + out * dir[i]);
  }

  function bendLeads(at, base) {
    const cos = Math.cos(base), sin = Math.sin(base);
    const turn = ([x, y, z]) => [x * cos - z * sin, y, x * sin + z * cos]; // turntable to base plate
    for (const [name, side] of [['shoulder', 1], ['elbow', -1]]) {
      const z = side * (SIDE + FACE - SERVO_LEAD.y), start = turn([-SERVO_LEAD.x - 7, pivotY - 1, z]), end = plugEnd(name);
      leads[name]([turn([-SERVO_LEAD.x, pivotY, z]), start, bow(start, end[0], 118, [-0.5, 0, side * 0.85], 16), ...end], base);
    }
    // The claw's lead: over its servo, tied to the forearm, round the elbow, tied to the upper arm, down behind the column.
    const on = (a, b, distance) => { // point beside a link, and the link's upper side
      const x = at[b].x - at[a].x, y = at[b].y - at[a].y, l = Math.hypot(x, y), up = [-y / l, x / l];
      return { up, p: [at[a].x + (x / l) * distance + up[0] * CLIP.lift, pivotY + at[a].y + (y / l) * distance + up[1] * CLIP.lift, LEAD_LANE] };
    };
    const byWrist = (x, y) => [at.wrist.x + x, pivotY + at.wrist.y + y, LEAD_LANE + 1];
    const fore = on('elbow', 'wrist', CLIP.fore), upper = on('shoulder', 'elbow', CLIP.upper);
    const outX = fore.up[0] + upper.up[0], outY = fore.up[1] + upper.up[1], out = Math.hypot(outX, outY);
    const lift = FACE - SERVO_LEAD.y, neck = turn([-17, pivotY + 15, LEAD_LANE]), end = plugEnd('claw');
    leads.claw([
      ...[byWrist(CLAW.gearX + SERVO_LEAD.x, lift), byWrist(CLAW.gearX + 13, lift + 5), byWrist(16, lift + 14), fore.p,
        bow(fore.p, upper.p, 86, [outX / out, outY / out, 0]), upper.p].map(turn),
      neck, bow(neck, end[0], 100, [-0.8, 0.6, 0]), ...end,
    ], base);
  }

  function setPose({ base, shoulder, elbow, gripper }) {
    const at = points({ shoulder, elbow }, arm);
    turntable.rotation.y = -THREE.MathUtils.degToRad(90 + base);
    for (const [name, [a, b]] of Object.entries(LINKS)) {
      parts[name].position.set(at[a].x, at[a].y, 0);
      parts[name].rotation.z = Math.atan2(at[b].y - at[a].y, at[b].x - at[a].x);
    }
    triangle.position.set(at.elbow.x, at.elbow.y, 0); // these two never turn: the level rods hold them
    hand.position.set(at.wrist.x, at.wrist.y, 0);
    for (const { finger, side } of fingers) finger.rotation.y = -side * THREE.MathUtils.degToRad(gripper * CLAW.swing);
    bendLeads(at, THREE.MathUtils.degToRad(base));
  }

  // Between the finger pads, ahead of the wrist that the shoulder and elbow angles position.
  function tip() {
    hand.updateWorldMatrix(true, false);
    return hand.localToWorld(new THREE.Vector3(CLAW.gripX, CLAW.y, 0));
  }

  setPose({ base: 0, shoulder: 135, elbow: 90, gripper: 45 });
  return { group, setPose, tip };
}

// Small tools for building a model out of plain shapes, shared with desk-arm-metal-model.js.
export function createParts(THREE) {
  const node = (parent, x = 0, y = 0, z = 0) => {
    const g = new THREE.Group();
    g.position.set(x, y, z);
    parent.add(g);
    return g;
  };
  const mesh = (parent, geometry, material, x = 0, y = 0, z = 0) => {
    const m = new THREE.Mesh(geometry, material);
    m.position.set(x, y, z);
    m.castShadow = m.receiveShadow = true;
    parent.add(m);
    return m;
  };
  const box = (parent, sx, sy, sz, material, x, y, z) => mesh(parent, new THREE.BoxGeometry(sx, sy, sz), material, x, y, z);
  // Cylinder along z, from z0 to z1.
  const pin = (parent, x, y, z0, z1, r, material, sides = 20) => {
    const g = new THREE.CylinderGeometry(r, r, Math.abs(z1 - z0), sides).rotateX(Math.PI / 2);
    return mesh(parent, g, material, x, y, (z0 + z1) / 2);
  };

  // Joins everything that moves together into one mesh per material: under 50 meshes instead of several hundred.
  function bake(group, roots) {
    group.updateMatrixWorld(true);
    for (const root of roots) {
      const byMaterial = new Map(), toRoot = root.matrixWorld.clone().invert(), done = [];
      const collect = (o) => {
        if (o !== root && roots.includes(o)) return;
        if (o.isMesh) {
          const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
          byMaterial.set(o.material, [...(byMaterial.get(o.material) || []), g.applyMatrix4(toRoot.clone().multiply(o.matrixWorld))]);
          done.push(o);
        }
        o.children.forEach(collect);
      };
      collect(root);
      for (const o of done) { o.removeFromParent(); o.geometry.dispose(); }
      for (const [material, list] of byMaterial) mesh(root, mergeGeometries(list), material);
    }
  }
  return { node, mesh, box, pin, bake };
}

// The tight outline around circles [x, y, radius]: every rounded plate, bar and triangle of the kit.
export function outline(THREE, circles) {
  const STEPS = 24;
  const dots = circles.flatMap(([x, y, r]) => Array.from({ length: STEPS }, (_, i) => {
    const a = (i / STEPS) * 2 * Math.PI;
    return new THREE.Vector2(x + r * Math.cos(a), y + r * Math.sin(a));
  })).sort((p, q) => p.x - q.x || p.y - q.y);
  const half = (list) => {
    const hull = [];
    for (const p of list) {
      while (hull.length > 1 && hull.at(-1).clone().sub(hull.at(-2)).cross(p.clone().sub(hull.at(-2))) <= 1e-9) hull.pop();
      hull.push(p);
    }
    return hull.slice(0, -1);
  };
  return new THREE.Shape([...half(dots), ...half(dots.reverse())]);
}

// Claw gear. The left one is turned by half a tooth so the two mesh.
export function gear(THREE, { teeth, pitch }, halfTooth) {
  const dots = [];
  for (let i = 0; i < teeth; i++) {
    for (const [off, r] of [[-9, -1.4], [-4, 1.2], [4, 1.2], [9, -1.4]]) {
      const a = THREE.MathUtils.degToRad(((i + (halfTooth ? 0.5 : 0)) * 360) / teeth + off), radius = pitch + r;
      dots.push(new THREE.Vector2(radius * Math.cos(a), radius * Math.sin(a)));
    }
  }
  return new THREE.Shape(dots);
}
