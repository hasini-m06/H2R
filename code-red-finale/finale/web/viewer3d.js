// 3D body viewer: an animated, skinned GLB with orbit, play, scrub and download.
// Loaded as a module by index.html; app.js calls window.viewer3d.load(clipId) when the clip has a body file.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const box = document.getElementById("body3d");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1116);
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
box.prepend(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(2, 4, 3);
scene.add(sun);
const floor = new THREE.GridHelper(4, 16, 0x2a3440, 0x1d2630);
scene.add(floor);

// World axes at the floor origin: X red, Y green (up), Z blue, with letter labels at the tips.
const AXIS_LEN = 0.6;
scene.add(new THREE.AxesHelper(AXIS_LEN));
function axisLabel(text, color, pos) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  g.font = "bold 44px sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillStyle = color;
  g.fillText(text, 32, 34);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  sprite.scale.set(0.12, 0.12, 0.12);
  sprite.position.copy(pos);
  scene.add(sprite);
}
axisLabel("X", "#ff5050", new THREE.Vector3(AXIS_LEN + 0.07, 0, 0));
axisLabel("Y", "#50ff50", new THREE.Vector3(0, AXIS_LEN + 0.07, 0));
axisLabel("Z", "#5080ff", new THREE.Vector3(0, 0, AXIS_LEN + 0.07));

let mixer = null, action = null, duration = 0, current = null;
const playBtn = document.getElementById("body3d-play");
const scrub = document.getElementById("body3d-scrub");
const label = document.getElementById("body3d-label");
const dl = document.getElementById("body3d-download");

let lastW = -1;
// The panel is hidden until a clip has a body, so its size is only known later: check it every frame.
function resize() {
  const w = box.clientWidth;
  if (w === 0 || w === lastW) return;
  lastW = w;
  const h = Math.round(w * 0.75);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

// A skinned mesh's bounds come from its rest pose, so frame the body by its root joint instead.
let root = null;
const ABOVE_ROOT = new THREE.Vector3(0, -0.1, 0);  // the body is centred just below the pelvis
function frame(model) {
  root = model.getObjectByName("joint_0");
  root.updateWorldMatrix(true, false);
  const target = root.getWorldPosition(new THREE.Vector3()).add(ABOVE_ROOT);
  controls.target.copy(target);
  camera.position.copy(target).add(new THREE.Vector3(0.5, 0.2, -3.0));  // SMPL-X faces -z: start from the front
  controls.update();
}
function follow() {  // keep the body centred while it moves; the user's orbit angle is kept
  if (!root) return;
  const target = root.getWorldPosition(new THREE.Vector3()).add(ABOVE_ROOT);
  const offset = camera.position.clone().sub(controls.target);
  controls.target.copy(target);
  camera.position.copy(target).add(offset);
}

async function load(clipId) {
  if (current === clipId) return;
  current = clipId;
  try { await loadFile(clipId); } catch (err) { current = null; throw err; }  // a failed load can be retried
}
async function loadFile(clipId) {
  const url = `/clips/${clipId}/rgbmocap/body.glb`;
  dl.href = url;
  dl.setAttribute("download", `body_${clipId.slice(0, 8)}.glb`);
  const gltf = await new GLTFLoader().loadAsync(url);
  scene.children.filter((c) => c.userData.body).forEach((c) => scene.remove(c));
  gltf.scene.userData.body = true;
  scene.add(gltf.scene);
  frame(gltf.scene);
  mixer = new THREE.AnimationMixer(gltf.scene);
  mixer.update(0);
  action = mixer.clipAction(gltf.animations[0]);
  action.play();
  duration = gltf.animations[0].duration;
  scrub.max = String(duration);
  scrub.value = "0";
  playBtn.textContent = "Pause";
}

playBtn.addEventListener("click", () => {
  if (!action) return;
  const paused = action.paused;
  action.paused = !paused;
  playBtn.textContent = paused ? "Pause" : "Play";
});
scrub.addEventListener("input", () => {
  if (!mixer) return;
  action.paused = true;
  playBtn.textContent = "Play";
  action.time = Number(scrub.value);  // the action's own time: the label and the pose both follow it
  mixer.update(0);
});

const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  resize();
  const dt = clock.getDelta();
  if (mixer && action && !action.paused) {
    mixer.update(dt);
    if (action.time >= duration) action.time = 0;
    scrub.value = String(action.time);
  }
  if (mixer) { root && root.updateWorldMatrix(true, false); follow(); }
  if (mixer && action && root) {
    const p = root.getWorldPosition(new THREE.Vector3());
    label.textContent = `${action.time.toFixed(2)} s / ${duration.toFixed(2)} s\nroot x ${p.x.toFixed(2)}, y ${p.y.toFixed(2)}, z ${p.z.toFixed(2)} m`;
  }
  controls.update();
  renderer.render(scene, camera);
});

window.viewer3d = { load: (id) => load(id).catch((err) => { label.textContent = "3D body: " + err.message; }) };
if (window.pendingBody) window.viewer3d.load(window.pendingBody);  // a clip opened before this module finished loading
