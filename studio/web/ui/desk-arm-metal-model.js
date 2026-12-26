// 3D model of the metal desk arm: U-brackets, MG996R / MG995 servos and a geared claw with parallel jaws.
// Every length comes from CONFIG in core/desk-arm-metal.js, so the drawing follows once the real arm is measured. How the
// brackets are cut is a guess at a typical kit, not the owner's arm. Built once in millimetres; setPose only turns parts.
//
// Every link lies along +x with y up; its joint axis is z (operator's right). Ears of a U-bracket run outside the servo they hold.
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';
import { createParts, gear, outline } from './desk-arm-model.js';

const SHEET = 2, BEVEL = 0.3; // aluminium
const EAR = 26, EAR_R = 11; // ears of a bracket each side of the servo, and their rounded ends
const SHAFT = 10.2; // a servo's shaft sits this far from the end of its case
const COLOUR = { shoulder: 0x00a0ff, elbow: 0x00dc00, hand: 0xff7800 }; // same as the marks on the user's own arm

export function createMetalArm(THREE, arm) {
  const { node, mesh, box, pin, bake } = createParts(THREE), { config } = arm, { arm: A, claw: C, clearance: K } = config;
  const has = (n) => config.joints.find((j) => j.name === n);

  const alu = new THREE.MeshStandardMaterial({ color: 0xc3c8cd, roughness: 0.42, metalness: 0.88 });
  const steel = new THREE.MeshStandardMaterial({ color: 0x8d9297, roughness: 0.3, metalness: 0.95 });
  const brass = new THREE.MeshStandardMaterial({ color: 0xb8923f, roughness: 0.35, metalness: 0.9 });
  const plastic = new THREE.MeshStandardMaterial({ color: 0x17191b, roughness: 0.55 });
  const lid = new THREE.MeshStandardMaterial({ color: 0x232629, roughness: 0.45 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x08090a, roughness: 0.9 });
  const rubber = new THREE.MeshStandardMaterial({ color: 0x202224, roughness: 0.95 });
  const sticker = Object.fromEntries(Object.entries({ MG996R: 0xd9a21b, MG995: 0x3f6fb5 }).map(([n, color]) => [n, new THREE.MeshStandardMaterial({ color, roughness: 0.6 })]));
  const paper = new THREE.MeshStandardMaterial({ color: 0xe9e7df, roughness: 0.7 });
  const mark = Object.fromEntries(Object.entries(COLOUR).map(([n, c]) => [n, new THREE.MeshStandardMaterial({ color: new THREE.Color(c).multiplyScalar(0.25), emissive: c, emissiveIntensity: 0.6, roughness: 0.8, toneMapped: false })]));

  const hole = (x, y, r) => new THREE.Path().absarc(x, y, r, 0, 2 * Math.PI);
  const rounded = (x0, x1, y0, y1, r = 3) => outline(THREE, [[x0 + r, y0 + r, r], [x1 - r, y0 + r, r], [x1 - r, y1 - r, r], [x0 + r, y1 - r, r]]);
  // Sheet metal cut to `shape`, middle of its thickness at z = 0, edges broken.
  function sheet(parent, shape, holes = [], material = alu, thick = SHEET) {
    shape.holes.push(...holes.map((h) => hole(...h)));
    const g = new THREE.ExtrudeGeometry(shape, { depth: thick - 2 * BEVEL, bevelThickness: BEVEL, bevelSize: BEVEL, bevelOffset: -BEVEL, bevelSegments: 1, curveSegments: 10 });
    return mesh(parent, toCreasedNormals(g.translate(0, 0, BEVEL - thick / 2), Math.PI / 6), material);
  }
  const put = (m, x, y, z, rx = 0, ry = 0) => { m.position.set(x, y, z); m.rotation.set(rx, ry, 0); return m; };
  const LEVEL = Math.PI / 2; // turn about x that lays a sheet flat: shape y becomes z
  // Cross-head screw on a face at (x, y, z); looks along +z before turning.
  function screw(parent, x, y, z, { rx = 0, ry = 0, r = 2.4 } = {}) {
    const s = node(parent, x, y, z);
    s.rotation.set(rx, ry, 0);
    mesh(s, new THREE.SphereGeometry(r * 1.25, 14, 5, 0, 2 * Math.PI, 0, 0.93).rotateX(Math.PI / 2).translate(0, 0, -r * 0.75), steel);
    for (const turn of [0, Math.PI / 2]) box(s, r * 1.3, r * 0.28, 0.25, dark, 0, 0, r * 0.48).rotation.z = turn;
  }

  // MG996R / MG995: origin on its shaft at the middle of the case, shaft along +z, long side of the case towards -x.
  function servo(parent, name) {
    const s = node(parent), type = has(name).servo, [long, wide, tall] = config.servos[type].size_mm, mid = SHAFT - long / 2;
    const back = -EAR + 5, top = back + tall - 6.7; // the case without the round boss and the shaft
    box(s, long, wide, 8, lid, mid, 0, back + 4);
    box(s, long - 0.8, wide - 0.8, 0.8, dark, mid, 0, back + 8.3);
    box(s, long, wide, top - back - 17.4, plastic, mid, 0, (back + 8.7 + top - 8.7) / 2);
    box(s, long - 0.8, wide - 0.8, 0.8, dark, mid, 0, top - 8.3);
    box(s, long, wide, 8, lid, mid, 0, top - 4);
    const flange = top - 10;
    for (const end of [-1, 1]) { // mounting ears
      box(s, 6.8, wide - 1.5, 2.6, plastic, mid + end * (long / 2 + 3.2), 0, flange);
      for (const y of [-5, 5]) screw(s, mid + end * (long / 2 + 3.6), y, flange + 1.3, { r: 2 });
    }
    pin(s, 0, 0, top, top + 1.4, 9.6, plastic, 28);
    pin(s, -14, 0, top, top + 1.4, 5.5, plastic, 20);
    pin(s, 0, 0, top + 1.4, top + 5.5, 2.95, brass, 25); // 25-tooth shaft
    for (const [x, y] of [[-26.5, -7.5], [-26.5, 7.5], [6.2, -7.5], [6.2, 7.5]]) pin(s, x, y, back - 0.12, back, 1.5, steel, 10); // long case screws
    for (const side of [1, -1]) { // maker's label on the long faces
      box(s, 26, 0.1, 13, paper, mid, side * (wide / 2 + 0.04), 0.4);
      box(s, 26, 0.1, 4.2, sticker[type], mid, side * (wide / 2 + 0.09), 4.8);
      for (const [w, z] of [[17, 0.6], [12, -2], [15, -4.2]]) box(s, w, 0.1, 0.7, dark, mid - 3, side * (wide / 2 + 0.09), z);
    }
    box(s, 3, 6.5, 3.2, dark, mid - long / 2 - 1, 0, back + 5); // strain relief of its lead
    return s;
  }
  // Round metal horn on a shaft along z, screwed to the inside of an ear.
  function horn(parent, z = EAR) {
    pin(parent, 0, 0, z - SHEET / 2 - 2.6, z - SHEET / 2, 10.5, alu, 36);
    pin(parent, 0, 0, z - SHEET / 2 - 6, z - SHEET / 2 - 2.6, 4.6, alu, 24);
  }

  // U-bracket: two ears that turn on the joint axis and the web that joins them `length` ahead.
  function bracket(parent, length, colour, driven) {
    const slot = Math.max(16, length - 16);
    for (const side of [1, -1]) {
      const ear = outline(THREE, [[0, 0, EAR_R], [length - 3, 8, 3], [length - 3, -8, 3]]);
      put(sheet(parent, ear, [[0, 0, 3.2], [8, 0, 1.4], [-8, 0, 1.4], [slot, 4.5, 1.9], [slot, -4.5, 1.9], ...(length > 36 ? [[slot - 9, 0, 3]] : [])]), 0, 0, side * EAR);
      const out = { ry: side > 0 ? 0 : Math.PI };
      screw(parent, 0, 0, side * (EAR + SHEET / 2), out);
      pin(parent, 0, 0, side * (EAR + SHEET / 2), side * (EAR + SHEET / 2 + 0.9), 5.4, colour, 28); // its colour, as a washer
      if (side > 0 && driven) for (const x of [-8, 8]) screw(parent, x, 0, side * (EAR + SHEET / 2), { ...out, r: 1.5 });
    }
    if (driven) horn(parent);
    pin(parent, 0, 0, -EAR + SHEET / 2, -EAR + 5, 5, steel, 24); // ball bearing opposite the horn
    put(sheet(parent, rounded(-EAR - SHEET / 2, EAR + SHEET / 2, -11, 11, 2), [[0, 0, 5], [-12, 6, 1.6], [12, 6, 1.6], [-12, -6, 1.6], [12, -6, 1.6], [-20, 0, 2.4], [20, 0, 2.4]]), length, 0, 0, 0, Math.PI / 2);
  }
  // From a web `from` to the next joint at `to`: a cradle of two plates around the servo there, or a plain spacer without one.
  function cradle(parent, from, to, name) {
    const half = config.servos.MG995.size_mm[1] / 2 + SHEET / 2 + 0.2, end = to - 4;
    for (const side of [1, -1]) {
      const plate = rounded(from + SHEET, end, -17, 17, 3), holes = [];
      for (let x = from + 9; x < end - 5; x += 9) holes.push([x, -11, 1.7], [x, 11, 1.7]);
      if (end - from > 30) holes.push([(from + end) / 2, 0, 5.5]);
      put(sheet(parent, plate, holes), 0, side * half, 0, LEVEL);
      box(parent, SHEET, 7, 30, alu, from + SHEET, side * (half - 3.5), 0); // folded foot, bolted to the web
      for (const z of [-11, 11]) screw(parent, from + SHEET * 1.5, side * (half - 4.5), z, { ry: Math.PI / 2, r: 1.8 });
      for (const z of [-13, 13]) screw(parent, end - 5, side * (half + SHEET / 2), z, { rx: -side * Math.PI / 2, r: 1.8 });
    }
    if (has(name)) servo(node(parent, to, 0, 0), name);
    else box(parent, 18, 2 * half - SHEET, 2 * EAR - SHEET, alu, to - 6, 0, 0); // bolted stiff
  }

  const group = new THREE.Group(), mm = node(group);
  mm.scale.setScalar(0.001);
  const fixed = node(mm), turntable = node(mm);
  const upper = node(turntable, 0, A.pivot_mm, 0), fore = node(upper, A.upper_mm, 0, 0), wrist = node(fore, A.fore_mm, 0, 0), hand = node(wrist);
  const deck = K.base_height_mm - 14; // top of the turning plate

  // base: a plate with rubber feet, four posts, the servo that turns everything, and a ball bearing ring
  fixed.rotation.y = -Math.PI / 2;
  const wide = K.base_radius_mm + 12, posts = [[-1, -1], [-1, 1], [1, 1], [1, -1]].map((p) => p.map((v) => v * (wide - 12)));
  put(sheet(fixed, rounded(-wide, wide, -wide, wide, 9), [...posts.map(([x, z]) => [x + Math.sign(x) * 5, z, 2]), [0, 0, 7]], alu, 3), 0, 4.5, 0, LEVEL);
  put(sheet(fixed, rounded(-wide + 5, wide - 5, -wide + 5, wide - 5, 7), [[0, 0, 13]], alu, 3), 0, deck - 9, 0, LEVEL);
  for (const [x, z] of posts) {
    mesh(fixed, new THREE.CylinderGeometry(3.4, 3.4, deck - 9 - 1.5 - 6, 6), brass, x, (deck - 9 - 1.5 + 6) / 2, z);
    mesh(fixed, new THREE.CylinderGeometry(6, 7, 3, 20), rubber, x, 1.5, z);
    screw(fixed, x, deck - 7.5, z, { rx: -Math.PI / 2, r: 2.8 });
  }
  if (has('base')) { const s = servo(node(fixed, 0, deck - 11 - EAR + 2, 0), 'base'); s.rotation.x = -Math.PI / 2; }
  mesh(fixed, new THREE.CylinderGeometry(K.base_radius_mm - 4, K.base_radius_mm - 4, 3, 56), steel, 0, deck - 6, 0);
  mesh(turntable, new THREE.CylinderGeometry(K.base_radius_mm - 6, K.base_radius_mm - 6, 2, 56), dark, 0, deck - 3.6, 0); // the gap in the bearing
  put(sheet(turntable, rounded(-34, 34, -34, 34, 14), [[24, 24, 2], [-24, 24, 2], [24, -24, 2], [-24, -24, 2]], alu, 2.6), 0, deck - 1.3, 0, LEVEL);
  for (const x of [-24, 24]) for (const z of [-15, 15]) screw(turntable, x, deck, z, { rx: -Math.PI / 2, r: 2.6 });

  // the shoulder servo stands on the turning plate, its cradle pointing up
  const column = node(turntable);
  column.rotation.z = Math.PI / 2;
  cradle(column, deck - SHEET, A.pivot_mm, 'shoulder');

  const web = (length) => Math.round(length * 0.42);
  bracket(upper, web(A.upper_mm), mark.shoulder, has('shoulder'));
  cradle(upper, web(A.upper_mm), A.upper_mm, 'elbow');
  bracket(fore, web(A.fore_mm), mark.elbow, has('elbow'));
  cradle(fore, web(A.fore_mm), A.fore_mm, 'wrist_pitch');

  // the hand: a short bracket, the servo that rolls it, and the claw
  const pivotX = A.grip_mm - C.link_mm * Math.cos(THREE.MathUtils.degToRad(C.lean_deg)), palm = pivotX - 13, short = Math.max(20, palm - 48);
  bracket(wrist, short, mark.hand, has('wrist_pitch'));
  if (has('wrist_roll')) {
    const s = servo(node(wrist, palm - EAR + 1, 0, 0), 'wrist_roll');
    s.rotation.set(0, Math.PI / 2, 0);
    for (const z of [-13.5, 27.5]) box(wrist, palm - 10 - short, 13, SHEET, alu, (palm - 10 + short) / 2, 0, z); // arms that hold its mounting ears
  } else for (const z of [-14, 14]) box(wrist, palm - short, 14, SHEET, alu, (palm + short) / 2, 0, z);
  const disc = node(hand, palm - 1, 0, 0);
  disc.rotation.y = Math.PI / 2;
  pin(disc, 0, 0, -3.6, 0, 10.5, alu, 36);
  put(sheet(hand, rounded(-24, 24, -9, 9, 3), [[14, 0, 2], [-14, 0, 2]], alu, 2.4), palm, 0, 0, 0, Math.PI / 2);

  // Each jaw hangs on two equal links and so stays parallel; `off` puts the pad faces together when the claw is shut.
  const off = C.finger_mm + 2, pivotZ = off + C.link_mm * Math.sin(THREE.MathUtils.degToRad(C.lean_deg)), APART = 9, cogs = { big: pivotZ / 2, small: pivotZ / 4 };
  for (const y of [-6.5, 6.5]) {
    const holes = [1, -1].flatMap((s) => [[pivotX, s * pivotZ, 1.6], [pivotX, s * (pivotZ + APART), 1.6]]);
    put(sheet(hand, rounded(palm, pivotX + 7, -pivotZ - APART - 6, pivotZ + APART + 6, 5), holes), 0, y, 0, LEVEL);
  }
  const flat = (parent, shape, y, material, thick) => put(sheet(parent, shape, [], material, thick), 0, y, 0, LEVEL);
  const jaws = [1, -1].map((side) => {
    const inner = node(hand, pivotX, 0, side * pivotZ), outer = node(hand, pivotX, 0, side * (pivotZ + APART)), idler = node(hand, pivotX, 0, side * cogs.small), jaw = node(hand);
    flat(inner, gear(THREE, { teeth: 20, pitch: cogs.big - 0.6 }, side < 0), -2, steel, 4);
    flat(idler, gear(THREE, { teeth: 10, pitch: cogs.small - 0.6 }, side < 0), -2, brass, 4);
    for (const link of [inner, outer]) {
      flat(link, outline(THREE, [[0, 0, 4], [C.link_mm, 0, 3.6]]), 2.4, alu, 3);
      for (const x of [0, C.link_mm]) screw(link, x, x ? 5.6 : 7.5, 0, { rx: -Math.PI / 2, r: 2 });
    }
    screw(idler, 0, 7.5, 0, { rx: -Math.PI / 2, r: 2 });
    // at the end of the links: a carrier, the aluminium jaw along the pad, and the rubber face
    flat(jaw, rounded(-5, 5, side > 0 ? off - 6 : -off - APART - 4, side > 0 ? off + APART + 4 : 6 - off, 3), -1.2, alu, 3);
    box(jaw, C.pad_mm, C.pad_wide_mm, C.finger_mm - 3, alu, 0, 0, side * (3 + (C.finger_mm - 3) / 2));
    box(jaw, C.pad_mm - 1, C.pad_wide_mm - 1, 3, rubber, 0, 0, side * 1.5);
    for (let x = -C.pad_mm / 2 + 3; x < C.pad_mm / 2 - 1; x += 3) box(jaw, 0.7, C.pad_wide_mm - 1, 0.2, dark, x, 0, side * 0.05); // grooves
    for (const x of [-7, 7]) screw(jaw, x, 0, side * C.finger_mm, { ry: side > 0 ? 0 : Math.PI, r: 1.8 });
    return { inner, outer, idler, jaw, side };
  });
  if (has('gripper')) { // on top, so that it never meets the table; its shaft turns one of the small gears
    const s = servo(node(hand, pivotX, 6.5 + SHEET / 2 + EAR + 4, cogs.small), 'gripper');
    s.rotation.set(Math.PI / 2, 0, Math.PI / 2);
    for (const z of [-32, 21]) box(hand, 14, 22, SHEET, alu, pivotX, 18, z);
  }

  bake(group, [fixed, turntable, upper, fore, wrist, hand, ...jaws.flatMap(({ inner, outer, idler, jaw }) => [inner, outer, idler, jaw])]);

  function setPose(q) {
    const { base, upper: a, fore: b, hand: c, roll, gripper } = arm.lean(q), rad = THREE.MathUtils.degToRad, link = rad(arm.linkAt(gripper)), { out, ahead } = arm.jaw(gripper);
    turntable.rotation.y = -rad(90 + base);
    upper.rotation.z = rad(a);
    fore.rotation.z = rad(b - a);
    wrist.rotation.z = rad(c - b);
    hand.rotation.x = -rad(roll); // + lifts the operator's right side, +z
    for (const j of jaws) {
      j.inner.rotation.y = j.outer.rotation.y = -j.side * link;
      j.idler.rotation.y = j.side * link * (cogs.big / cogs.small);
      j.jaw.position.set(A.grip_mm + ahead, 0, j.side * out);
    }
  }
  setPose(arm.HOME);
  return { group, setPose, jaws: jaws.map((j) => j.jaw) };
}
