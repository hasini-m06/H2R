// 3D view of a 2D->3D reconstruction: recovered camera, lift rays, lifted cube/hand tracks,
// and (for synthetic clips) ground-truth ghosts so the reconstruction error is visible.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const HEX = { red: 0xff6b5e, blue: 0x5f9dff, yellow: 0xf2cf5b, lime: 0xb8f56c };
  const PAPER = { red: 0xcd3c4b, blue: 0x5fc3e1, yellow: 0xfacd0f, lime: 0xb4dc3c }; // the team's real paper, for the live scene
  // Hand: bones as [joint, joint, radius in m], and the joints around the palm.
  const BONES = [[0, 1, 0.013], [1, 2, 0.012], [2, 3, 0.0105], [3, 4, 0.009], [0, 5, 0.012], [0, 9, 0.012], [0, 13, 0.012], [0, 17, 0.012], [5, 9, 0.011], [9, 13, 0.011], [13, 17, 0.011],
    ...[5, 9, 13, 17].flatMap((a) => [[a, a + 1, 0.0095], [a + 1, a + 2, 0.0085], [a + 2, a + 3, 0.0075]])];
  const PALM = [0, 1, 5, 9, 13, 17], PALM_HALF = 0.011;

  const LIVE_Z = 0.3, TRAIL = 1500, SCREEN = 0.22; // SCREEN: m from the drawn camera to the picture it shows
  const CUBE_IDS = { red: 'cube-01', blue: 'cube-02', yellow: 'cube-03', lime: 'cube-04' };
  const finite = (v) => v !== null && v !== undefined && Number.isFinite(Number(v));
  function tableXYZ(position) {
    if (!position || !finite(position.x) || !finite(position.z)) return null;
    const height = finite(position.h) ? Number(position.h) : finite(position.y) ? Number(position.y) - CR.world.TABLE.top : null;
    return finite(height) ? { x: Number(position.x), y: -Number(position.z), z: Number(height) } : null;
  }
  function coordinateLines(color, position, uncertainty = null, source = 'RGB estimate', yaw = null) {
    const id = CUBE_IDS[color] || `cube-${color}`;
    const xyz = tableXYZ(position);
    const quality = [color === 'lime' ? `Detected — Target Unverified · ${source}` : source, finite(yaw) ? `yaw ${(Number(yaw) * 180 / Math.PI).toFixed(0)}°` : null,
      finite(uncertainty) ? `σZ ${Number(uncertainty).toFixed(3)} m` : null].filter(Boolean).join(' · ');
    if (!xyz) return [id, 'XYZ unavailable', '', '', quality];
    return [id, `X: ${xyz.x.toFixed(3)} m`, `Y: ${xyz.y.toFixed(3)} m`, `Z: ${xyz.z.toFixed(3)} m`,
      quality];
  }

  async function init(container) {
    const THREE = await import('three');
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    const { RoomEnvironment } = await import('three/addons/environments/RoomEnvironment.js');
    const { RoundedBoxGeometry } = await import('three/addons/geometries/RoundedBoxGeometry.js');
    const W = CR.world, T = W.TABLE, B = W.BIN;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x080b0b);
    renderer.toneMapping = THREE.NeutralToneMapping; // keeps the papers' colours as filmed
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.45;
    const camera = new THREE.PerspectiveCamera(42, 4 / 3, 0.05, 30);
    camera.position.set(-0.55, 1.2, 1.15);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.8, 0.28);
    controls.enableDamping = true;
    const sun = new THREE.DirectionalLight(0xffffff, 1.9);
    sun.position.set(0.6, 3, 1.4);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -0.8, right: 0.8, top: 0.8, bottom: -0.8, near: 0.5, far: 5 });
    sun.shadow.bias = -0.0005;
    scene.add(sun, new THREE.AmbientLight(0xffffff, 0.35));
    const mat = (c, extra) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, ...extra });
    const box = (sx, sy, sz, m, parent = scene) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), m);
      mesh.receiveShadow = true;
      parent.add(mesh);
      return mesh;
    };
    const bench = new THREE.Group(); // the synthetic clips' table and markers; a live scene draws its own
    scene.add(bench);
    box(T.maxX - T.minX, 0.04, T.maxZ - T.minZ, mat(0x4a4637), bench).position.set(0, T.top - 0.02, (T.minZ + T.maxZ) / 2);
    for (const f of CR.demo.FIDUCIALS) box(0.03, 0.004, 0.03, mat(0xe628dc), bench).position.set(f.x, T.top + 0.002, f.z);

    let dynamic = [];
    const keep = (o) => {
      scene.add(o);
      dynamic.push(o);
      return o;
    };
    const line = (pts, color, opacity = 1) => keep(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(p.x, p.y, p.z))), new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity })));
    let cubes = {}, ghosts = {}, rays = {}, labels = {}, hand = null, camPos = null, data = null, live = null, showXYZ = true;

    function makeCoordinateLabel(color) {
      const canvas = document.createElement('canvas');
      canvas.width = 256; canvas.height = 96;
      const ctx = canvas.getContext('2d');
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false, depthWrite: false, toneMapped: false }));
      sprite.scale.set(0.19, 0.071, 1);
      sprite.renderOrder = 20;
      const marker = new THREE.Mesh(new THREE.SphereGeometry(0.004, 8, 6), new THREE.MeshBasicMaterial({ color: HEX[color] || 0xffffff, toneMapped: false }));
      marker.renderOrder = 19;
      keep(sprite); keep(marker);
      return { canvas, ctx, texture, sprite, marker, color };
    }

    function updateCoordinateLabel(label, position, cubeSize, source, offsetZ = 0, uncertainty = null, yaw = null) {
      const xyz = tableXYZ(position), valid = !!xyz;
      label.sprite.userData.valid = label.marker.userData.valid = valid;
      label.sprite.visible = label.marker.visible = showXYZ && valid;
      if (!valid) return;
      const y = finite(position.h) ? T.top + Number(position.h) : Number(position.y);
      label.marker.position.set(Number(position.x), y + cubeSize / 2 + 0.006, Number(position.z) + offsetZ);
      label.sprite.position.set(Number(position.x), y + cubeSize / 2 + 0.045, Number(position.z) + offsetZ);
      const lines = coordinateLines(label.color, position, uncertainty, source, yaw), ctx = label.ctx;
      ctx.clearRect(0, 0, label.canvas.width, label.canvas.height);
      ctx.font = 'bold 15px monospace';
      const idWidth = ctx.measureText(lines[0]).width;
      ctx.font = '13px monospace';
      const valuesWidth = Math.max(...lines.slice(1, 4).map((line) => ctx.measureText(line).width));
      ctx.font = '9px monospace';
      const qualityWidth = ctx.measureText(lines[4]).width;
      const backingWidth = Math.min(label.canvas.width, Math.ceil(Math.max(idWidth, valuesWidth, qualityWidth) + 10));
      ctx.fillStyle = 'rgba(8, 11, 11, 0.46)'; ctx.fillRect(0, 0, backingWidth, label.canvas.height);
      ctx.shadowColor = 'rgba(0, 0, 0, 0.9)'; ctx.shadowBlur = 3;
      ctx.fillStyle = label.color === 'red' ? '#ff9a90' : label.color === 'blue' ? '#9cc4ff' : label.color === 'yellow' ? '#f7e18f' : '#b8f56c';
      ctx.font = 'bold 15px monospace'; ctx.fillText(lines[0], 5, 17);
      ctx.fillStyle = 'rgba(232, 240, 233, 0.92)'; ctx.font = '13px monospace';
      ctx.fillText(lines[1], 5, 35); ctx.fillText(lines[2], 5, 51); ctx.fillText(lines[3], 5, 67);
      ctx.font = '9px monospace'; ctx.fillStyle = 'rgba(170, 184, 176, 0.9)'; ctx.fillText(lines[4], 5, 84, 246);
      label.texture.needsUpdate = true;
    }

    function setCoordinateVisibility(on) {
      showXYZ = !!on;
      for (const label of Object.values(labels)) {
        label.sprite.visible = showXYZ && label.sprite.userData.valid === true;
        label.marker.visible = showXYZ && label.marker.userData.valid === true;
      }
      if (live) for (const own of Object.values(live.cubes)) {
        own.coord.sprite.visible = showXYZ && own.coord.sprite.userData.valid === true;
        own.coord.marker.visible = showXYZ && own.coord.marker.userData.valid === true;
      }
    }

    function clear() {
      for (const o of dynamic) {
        scene.remove(o);
        o.traverse((x) => {
          if (x.geometry) x.geometry.dispose();
          if (x.material) { if (x.material.map) x.material.map.dispose(); x.material.dispose(); }
        });
      }
      dynamic = [];
      cubes = {};
      ghosts = {};
      rays = {};
      labels = {};
    }

    // Camera centre in the table frame: C = -[r1 r2 n]^T t.
    function cameraCentre(cal) {
      const t = cal.t, neg = [-t[0], -t[1], -t[2]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      return { x: dot(cal.r1, neg) / dot(cal.r1, cal.r1), y: T.top + dot(cal.n, neg), z: dot(cal.r2, neg) / dot(cal.r2, cal.r2) };
    }

    function addBins(bins) {
      bins.forEach((color, i) => {
        const g = keep(new THREE.Group());
        g.position.set(B.xs[i], T.top, B.z);
        const o = B.inner + B.wall, m = mat(color ? HEX[color] : 0x555555, { transparent: true, opacity: 0.55 });
        box(o * 2, B.floor, o * 2, m, g).position.y = B.floor / 2;
        for (const s of [-1, 1]) {
          box(B.wall, B.height, o * 2, m, g).position.set(s * (B.inner + B.wall / 2), B.height / 2, 0);
          box(o * 2, B.height, B.wall, m, g).position.set(0, B.height / 2, s * (B.inner + B.wall / 2));
        }
      });
    }

    // recon from CR.lift3d.reconstruct (+ bins); clip optional (synthetic ground truth).
    function load(recon, clip) {
      clear();
      live = null;
      bench.visible = true;
      data = { recon, clip };
      if (!recon || !recon.ok) return;
      addBins(recon.bins || []);
      camPos = cameraCentre(recon.cal);
      const camMesh = keep(new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.1, 4), mat(0x72dfe0)));
      camMesh.position.set(camPos.x, camPos.y, camPos.z);
      for (const [color, c] of Object.entries(recon.cubes)) {
        if (color === 'lime' && !CR.cubeMode?.includeFourthCube) continue;
        line(c.track.filter(Boolean), HEX[color], 0.55);
        cubes[color] = keep(new THREE.Mesh(new THREE.BoxGeometry(W.CUBE, W.CUBE, W.CUBE), mat(HEX[color])));
        rays[color] = line([camPos, camPos], HEX[color], 0.35);
        labels[color] = makeCoordinateLabel(color);
        if (clip && clip.gt) ghosts[color] = keep(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(W.CUBE, W.CUBE, W.CUBE)), new THREE.LineBasicMaterial({ color: 0xffffff })));
      }
      line(recon.hand.filter(Boolean), 0xe0aa87, 0.4);
      hand = keep(new THREE.Mesh(new THREE.SphereGeometry(0.03, 14, 10), mat(0xe0aa87)));
    }

    function setFrame(k) {
      if (!data || !data.recon || !data.recon.ok) return;
      const { recon, clip } = data;
      for (const [color, c] of Object.entries(recon.cubes)) {
        if (color === 'lime' && !CR.cubeMode?.includeFourthCube) continue;
        const p = c.track[k];
        cubes[color].visible = !!p;
        rays[color].visible = !!p;
        labels[color].sprite.userData.valid = labels[color].marker.userData.valid = !!p;
        if (p) {
          cubes[color].position.set(p.x, p.y, p.z);
          rays[color].geometry.setFromPoints([new THREE.Vector3(camPos.x, camPos.y, camPos.z), new THREE.Vector3(p.x, p.y, p.z)]);
          updateCoordinateLabel(labels[color], p, W.CUBE, clip ? 'synthetic RGB estimate' : 'RGB estimate');
        }
        if (!p) labels[color].sprite.visible = labels[color].marker.visible = false;
        if (ghosts[color] && clip.gt[k]) {
          const g = clip.gt[k].cubes[color];
          ghosts[color].position.set(g.x, g.y, g.z);
        }
      }
      const h = recon.hand[k];
      hand.visible = !!h;
      if (h) hand.position.set(h.x, h.y, h.z);
    }

    // ---- live scene (core/live3d.js): table frame centred on the clicked rectangle, drawn where the bench was ----
    const place = (p) => new THREE.Vector3(p.x, T.top + p.h, p.z + LIVE_Z), UP = new THREE.Vector3(0, 1, 0);
    const shaded = (mesh) => Object.assign(mesh, { castShadow: true, receiveShadow: true, frustumCulled: false });

    // The colour most of the table has in the picture.
    function tableColour(cal, img) {
      const seen = [];
      for (let x = -0.25; x <= 0.25; x += 0.025) for (let z = -0.2; z <= 0.2; z += 0.025) {
        const [u, v] = CR.lift3d.projectPoint(cal, x, z, 0).map(Math.round), i = (v * img.w + u) * 4;
        if (u >= 0 && v >= 0 && u < img.w && v < img.h) seen.push([img.data[i], img.data[i + 1], img.data[i + 2]]);
      }
      const mid = (k) => seen.map((c) => c[k]).sort((a, b) => a - b)[seen.length >> 1] / 255;
      return seen.length ? new THREE.Color().setRGB(mid(0), mid(1), mid(2), THREE.SRGBColorSpace) : new THREE.Color(0xb8b6b0);
    }

    // A solid hand from its 21 joints: round bones, a filled palm.
    function makeHand() {
      const g = keep(new THREE.Group()), skin = mat(0xc98d6b, { roughness: 0.6 });
      const bones = BONES.map(([a, b, r]) => ({ a, b, r, rod: shaded(new THREE.Mesh(new THREE.CylinderGeometry(r * 0.94, r, 1, 14, 1, true), skin)), ends: [a, b].map(() => shaded(new THREE.Mesh(new THREE.SphereGeometry(r * 0.97, 14, 10), skin))) }));
      const palm = shaded(new THREE.Mesh(new THREE.BufferGeometry(), skin)), n = PALM.length, faces = [];
      skin.side = THREE.DoubleSide;
      palm.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(2 * n * 3), 3));
      for (let i = 1; i < n - 1; i++) faces.push(0, i, i + 1, n, n + i + 1, n + i);
      palm.geometry.setIndex(faces);
      for (const { rod, ends } of bones) g.add(rod, ...ends);
      g.add(palm);
      return { g, skin, set(joints) {
        const p = joints.map(place);
        for (const { a, b, rod, ends } of bones) {
          const d = p[b].clone().sub(p[a]), l = Math.max(1e-4, d.length());
          rod.position.copy(p[a]).addScaledVector(d, 0.5);
          rod.scale.y = l;
          rod.quaternion.setFromUnitVectors(UP, d.divideScalar(l));
          ends[0].position.copy(p[a]);
          ends[1].position.copy(p[b]);
        }
        const out = p[5].clone().sub(p[0]).cross(p[17].clone().sub(p[0])).normalize().multiplyScalar(PALM_HALF), at = palm.geometry.attributes.position;
        PALM.forEach((k, i) => { at.setXYZ(i, ...p[k].clone().add(out).toArray()); at.setXYZ(n + i, ...p[k].clone().sub(out).toArray()); });
        at.needsUpdate = true;
        palm.geometry.computeVertexNormals();
      } };
    }

    // img: the frame the corners were clicked on; shot: a canvas that always holds the frame of the state on show.
    function loadLive(cal, sizes, img, shot) {
      clear();
      data = null;
      bench.visible = false;
      const table = box(1, 0.02, 0.8, mat(tableColour(cal, img), { roughness: 0.85 }), keep(new THREE.Group()));
      table.position.set(0, T.top - 0.011, LIVE_Z);
      const texture = new THREE.CanvasTexture(shot);
      texture.colorSpace = THREE.SRGBColorSpace;
      const screen = keep(new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide, toneMapped: false })));
      screen.geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2));
      screen.geometry.setIndex([0, 1, 2, 0, 2, 3]);
      live = { sizes, zones: {}, cubes: {}, hands: [], table, texture, screen, frustum: keep(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x72dfe0 }))), t: -Infinity };
      aimLens(cal);
    }

    // The camera as calibrated at this moment: its place, its picture, and the lens the overlay looks through.
    const lens = new THREE.Camera();
    lens.matrixAutoUpdate = lens.matrixWorldAutoUpdate = false;
    function aimLens(cal) {
      const { view, projection } = CR.live3d.viewMatrices(cal), e = place(CR.live3d.eyeOf(cal));
      const c = [[-0.5, -0.5], [cal.w - 0.5, -0.5], [cal.w - 0.5, cal.h - 0.5], [-0.5, cal.h - 0.5]].map(([u, v]) => place(CR.live3d.atDepth(cal, u, v, SCREEN)));
      Object.assign(live, { eye: e, shape: cal.w / cal.h });
      live.screen.geometry.setAttribute('position', new THREE.Float32BufferAttribute(c.flatMap((p) => p.toArray()), 3));
      live.frustum.geometry.setFromPoints(c.flatMap((p, i) => [e, p, p, c[(i + 1) % 4]]));
      live.screen.frustumCulled = live.frustum.frustumCulled = false;
      lens.matrixWorldInverse.fromArray(view).multiply(new THREE.Matrix4().makeTranslation(0, -T.top, -LIVE_Z));
      lens.matrixWorld.copy(lens.matrixWorldInverse).invert();
      lens.projectionMatrix.fromArray(projection);
      lens.projectionMatrixInverse.copy(lens.projectionMatrix).invert();
    }

    // Seen stretches of a carried path are solid, guessed ones dashed and grey.
    function drawPath(own) {
      const parts = { seen: [], guessed: [] };
      own.points.slice(1).forEach((q, i) => { if (!q.first) parts[q.guessed ? 'guessed' : 'seen'].push(own.points[i].p, q.p); });
      for (const k of ['seen', 'guessed']) {
        own[k].geometry.dispose(); // a longer line needs a new buffer
        own[k].geometry = new THREE.BufferGeometry().setFromPoints(parts[k]);
      }
      own.guessed.computeLineDistances();
    }

    function setLive(s, cal) {
      if (!live) return;
      aimLens(cal);
      live.texture.needsUpdate = true;
      if (s.t < live.t) for (const own of Object.values(live.cubes)) { own.points = []; own.carried = false; drawPath(own); } // played from the start once more
      live.t = s.t;
      for (const [color, own] of Object.entries(live.cubes)) own.found = !!s.cubes[color];
      for (const [color, z] of Object.entries(s.zones)) {
        live.zones[color] ||= box(live.sizes.zone, 0.001, live.sizes.zone, mat(PAPER[color], { roughness: 0.9, transparent: true }), keep(new THREE.Group()));
        live.zones[color].position.copy(place({ ...z, h: 0.0005 }));
        live.zones[color].rotation.y = -(z.yaw || 0);
      }
      const cube = live.sizes.cube;
      for (const [color, c] of Object.entries(s.cubes)) {
        const own = (live.cubes[color] ||= {
          mesh: keep(shaded(new THREE.Mesh(new RoundedBoxGeometry(cube, cube, cube, 3, cube * 0.05), mat(PAPER[color], { transparent: true, roughness: 0.55 })))),
          rim: keep(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(cube, cube, cube)), new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.007, gapSize: 0.005, toneMapped: false }))).computeLineDistances(),
          ray: line([live.eye, live.eye], PAPER[color], 0.35), seen: keep(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: PAPER[color], toneMapped: false }))),
          guessed: keep(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: 0x9aa5a0, dashSize: 0.008, gapSize: 0.006 }))), points: [], carried: false, found: true, coord: makeCoordinateLabel(color),
        });
        const p = place(c.pos);
        for (const o of [own.mesh, own.rim]) { o.position.copy(p); o.rotation.y = -(c.yaw || 0); }
        own.hidden = c.stale;
          updateCoordinateLabel(own.coord, c.pos, cube, c.stale ? 'RGB estimate · hidden' : c.source === 'table' ? 'RGB/table estimate' : 'RGB estimate', LIVE_Z, c.pos.sd, c.yaw);
        own.ray.geometry.setFromPoints([live.eye, p]);
        for (const l of [own.ray, own.seen, own.guessed]) l.frustumCulled = false;
        if (c.state === 'carried') {
          own.points = [...own.points, { p, guessed: c.stale, first: !own.carried }].slice(-TRAIL);
          drawPath(own);
        }
        own.carried = c.state === 'carried';
      }
      s.hands.forEach((h, i) => (live.hands[i] ||= makeHand()).set(h));
      live.hands.forEach((h, i) => { h.g.visible = i < s.hands.length; });
    }

    // From the video's own camera, over the video: what is drawn off its object is the error. Everything is see-through there.
    let overVideo = false;
    function dress() {
      const over = overVideo;
      scene.background = over ? live.texture : null;
      live.table.visible = live.screen.visible = live.frustum.visible = !over;
      for (const z of Object.values(live.zones)) z.material.opacity = over ? 0.35 : 1;
      for (const c of Object.values(live.cubes)) {
        c.mesh.material.opacity = c.hidden ? 0.45 : over ? 0.6 : 1; // faint = hidden right now, position guessed
        c.mesh.visible = c.found;
        c.rim.visible = c.found && (c.hidden || over);
        c.rim.material.gapSize = c.hidden ? 0.005 : 0; // dashed only when guessed
        c.ray.visible = c.found && !c.hidden && !over;
        c.coord.sprite.visible = showXYZ && c.found && c.coord.sprite.userData.valid === true;
        c.coord.marker.visible = showXYZ && c.found && c.coord.marker.userData.valid === true;
      }
      for (const h of live.hands) { h.skin.transparent = over; h.skin.opacity = over ? 0.55 : 1; }
    }

    function resize() {
      const w = container.clientWidth, h = Math.round(w * 0.75);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    resize();
    addEventListener('resize', resize);
    return {
      load, setFrame, loadLive, setLive, setShowXYZ: setCoordinateVisibility, canvas: renderer.domElement,
      lookThroughVideo(on) { overVideo = on; },
      render() {
        controls.update();
        const { x: w, y: h } = renderer.getSize(new THREE.Vector2());
        if (live) dress(); else scene.background = null;
        if (!live || !overVideo) { renderer.setViewport(0, 0, w, h); return renderer.render(scene, camera); }
        const wide = Math.min(w, h * live.shape), high = wide / live.shape; // the whole picture, in its own shape
        renderer.setViewport(0, 0, w, h);
        renderer.setClearColor(0x080b0b); // the last pass left its own
        renderer.clear();
        renderer.setViewport((w - wide) / 2, (h - high) / 2, wide, high);
        renderer.autoClear = false;
        renderer.render(scene, lens);
        renderer.autoClear = true;
      },
    };
  }

  CR.reconView = { init, tableXYZ, coordinateLines };
})();
