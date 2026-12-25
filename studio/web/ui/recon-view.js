// 3D view of a 2D->3D reconstruction: recovered camera, lift rays, lifted cube/hand tracks,
// and (for synthetic clips) ground-truth ghosts so the reconstruction error is visible.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const HEX = { red: 0xff6b5e, blue: 0x5f9dff, yellow: 0xf2cf5b, lime: 0xb8f56c };
  const FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]];

  const LIVE_Z = 0.3, TRAIL = 400;

  async function init(container) {
    const THREE = await import('three');
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    const W = CR.world, T = W.TABLE, B = W.BIN;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x080b0b);
    container.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 4 / 3, 0.05, 30);
    camera.position.set(-0.55, 1.2, 1.15);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.8, 0.28);
    controls.enableDamping = true;
    const sun = new THREE.DirectionalLight(0xe6f2e8, 2.2);
    sun.position.set(1, 4, 3);
    scene.add(sun, new THREE.AmbientLight(0x7a8f84, 1.0));
    const mat = (c, extra) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, ...extra });
    const box = (sx, sy, sz, m, parent = scene) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), m);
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
    let cubes = {}, ghosts = {}, rays = {}, hand = null, camPos = null, data = null, live = null;

    function clear() {
      for (const o of dynamic) {
        scene.remove(o);
        o.traverse((x) => {
          if (x.geometry) x.geometry.dispose();
          if (x.material) x.material.dispose();
        });
      }
      dynamic = [];
      cubes = {};
      ghosts = {};
      rays = {};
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
        line(c.track.filter(Boolean), HEX[color], 0.55);
        cubes[color] = keep(new THREE.Mesh(new THREE.BoxGeometry(W.CUBE, W.CUBE, W.CUBE), mat(HEX[color])));
        rays[color] = line([camPos, camPos], HEX[color], 0.35);
        if (clip && clip.gt) ghosts[color] = keep(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(W.CUBE, W.CUBE, W.CUBE)), new THREE.LineBasicMaterial({ color: 0xffffff })));
      }
      line(recon.hand.filter(Boolean), 0xe0aa87, 0.4);
      hand = keep(new THREE.Mesh(new THREE.SphereGeometry(0.03, 14, 10), mat(0xe0aa87)));
    }

    function setFrame(k) {
      if (!data || !data.recon || !data.recon.ok) return;
      const { recon, clip } = data;
      for (const [color, c] of Object.entries(recon.cubes)) {
        const p = c.track[k];
        cubes[color].visible = !!p;
        rays[color].visible = !!p;
        if (p) {
          cubes[color].position.set(p.x, p.y, p.z);
          rays[color].geometry.setFromPoints([new THREE.Vector3(camPos.x, camPos.y, camPos.z), new THREE.Vector3(p.x, p.y, p.z)]);
        }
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
    const place = (p) => new THREE.Vector3(p.x, T.top + p.h, p.z + LIVE_Z);
    function loadLive(cal, sizes) {
      clear();
      data = null;
      bench.visible = false;
      const c = cameraCentre(cal);
      live = { sizes, eye: new THREE.Vector3(c.x, c.y, c.z + LIVE_Z), zones: {}, cubes: {}, trails: {}, hands: [] };
      box(1, 0.02, 0.8, mat(0x4a4637), keep(new THREE.Group())).position.set(0, T.top - 0.011, LIVE_Z);
      keep(new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.1, 4), mat(0x72dfe0))).position.copy(live.eye);
    }

    function setLive(s) {
      if (!live) return;
      for (const [color, z] of Object.entries(s.zones)) {
        live.zones[color] ||= keep(new THREE.Mesh(new THREE.BoxGeometry(live.sizes.zone, 0.002, live.sizes.zone), mat(HEX[color], { transparent: true, opacity: 0.5 })));
        live.zones[color].position.copy(place({ ...z, h: 0.001 }));
      }
      for (const [color, c] of Object.entries(s.cubes)) {
        const own = (live.cubes[color] ||= {
          mesh: keep(new THREE.Mesh(new THREE.BoxGeometry(live.sizes.cube, live.sizes.cube, live.sizes.cube), mat(HEX[color], { transparent: true }))),
          ray: line([live.eye, live.eye], HEX[color], 0.35), trail: line([live.eye, live.eye], HEX[color], 0.8), points: [],
        });
        const p = place(c.pos);
        own.mesh.position.copy(p);
        own.mesh.material.opacity = c.stale ? 0.35 : 1; // faint = hidden right now, last known place
        own.ray.geometry.setFromPoints([live.eye, p]);
        own.ray.frustumCulled = own.trail.frustumCulled = false;
        own.ray.visible = !c.stale;
        if (c.state === 'carried') {
          own.points = [...own.points, p].slice(-TRAIL);
          own.trail.geometry.dispose(); // a longer line needs a new buffer
          own.trail.geometry = new THREE.BufferGeometry().setFromPoints(own.points);
        }
      }
      s.hands.forEach((h, i) => {
        live.hands[i] ||= FINGERS.map((f) => line(f.map(() => live.eye), 0xe0aa87));
        FINGERS.forEach((f, k) => live.hands[i][k].geometry.setFromPoints(f.map((j) => place(h[j]))));
      });
      live.hands.forEach((h, i) => h.forEach((l) => { l.visible = i < s.hands.length; l.frustumCulled = false; }));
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
      load, setFrame, loadLive, setLive, canvas: renderer.domElement,
      render() {
        controls.update();
        renderer.render(scene, camera);
      },
    };
  }

  CR.reconView = { init };
})();
