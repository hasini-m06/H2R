// Runs the Studio's own trackers (MediaPipe JS, same models and options as the Human arm page) over the frames of prepare.py.
//   node_modules/.bin/electron --no-sandbox tools/human_arm_eval/track.js DATA_DIR CLIP [crop]     # -> CLIP.tracks.json
// crop: cuts each picture at the elbows, like a laptop camera close to you -> CLIP.crop.tracks.json
// CPU only, with software rendering, so it needs no graphics card. Start one process per clip to use all cores.
const { app, BrowserWindow, ipcMain, net, protocol } = require('electron');
const fs = require('fs'), os = require('os'), path = require('path');
const { pathToFileURL } = require('url');

const [dir, name, crop] = process.argv.slice(process.argv.findIndex((a) => path.resolve(a) === __filename) + 1);
const ROOT = path.resolve(__dirname, '../..'), PAGE = 'app://code-red/web/track-eval.html';
app.setPath('userData', fs.mkdtempSync(path.join(os.tmpdir(), 'human-arm-eval-')));
for (const [k, v] of [['use-angle', 'swiftshader'], ['enable-unsafe-swiftshader'], ['ozone-platform', 'headless']]) app.commandLine.appendSwitch(k, v);
protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } }]);

async function page() { // runs in the window
  const { readSync, openSync, readFileSync, writeFileSync } = require('fs'), { ipcRenderer } = require('electron');
  window.process = undefined; // or MediaPipe's loader takes the window for Node
  try {
    const { dir, name, crop } = await ipcRenderer.invoke('job'), clip = JSON.parse(readFileSync(`${dir}/${name}.json`)), { w, h } = clip;
    const { FilesetResolver, HandLandmarker, PoseLandmarker } = await import('/node_modules/@mediapipe/tasks-vision/vision_bundle.mjs');
    const files = await FilesetResolver.forVisionTasks('/node_modules/@mediapipe/tasks-vision/wasm');
    const options = (model) => ({ baseOptions: { modelAssetPath: `/web/assets/models/${model}.task`, delegate: 'CPU' }, runningMode: 'VIDEO' });
    const pose = await PoseLandmarker.createFromOptions(files, { ...options('pose_landmarker_full'), numPoses: 1 });
    const hand = await HandLandmarker.createFromOptions(files, { ...options('hand_landmarker'), numHands: 2 });
    const file = openSync(`${dir}/${name}.rgba`), data = new ImageData(w, h), scale = h < 480 ? 2 : 1; // the recordings are 192x256
    const small = new OffscreenCanvas(w, h), big = document.createElement('canvas'), keep = crop ? crop : 1;
    Object.assign(big, { width: w * scale, height: Math.round(h * scale * keep) });
    const frames = [];
    for (let i = 0; i < clip.n; i++) {
      readSync(file, data.data, 0, data.data.length, i * data.data.length);
      small.getContext('2d').putImageData(data, 0, 0);
      big.getContext('2d').drawImage(small, 0, 0, w * scale, h * scale);
      const t0 = performance.now(), at = Math.round(clip.t[i] * 1000) + 1, p = pose.detectForVideo(big, at), t1 = performance.now(), q = hand.detectForVideo(big, at);
      frames.push({ image: p.landmarks[0] || null, world: p.worldLandmarks[0] || null, hands: q.landmarks, handWorlds: q.worldLandmarks, ms: [t1 - t0, performance.now() - t1] });
    }
    writeFileSync(`${dir}/${name}${crop ? '.crop' : ''}.tracks.json`, JSON.stringify({ w: big.width, h: big.height, keep, frames }, (_, v) => (typeof v === 'number' ? +v.toFixed(5) : v)));
    ipcRenderer.send('done', `${name}: ${frames.filter((f) => f.world).length} of ${clip.n} frames with a body`);
  } catch (err) {
    ipcRenderer.send('done', null, err.stack || String(err));
  }
}

app.whenReady().then(() => {
  protocol.handle('app', (request) => (request.url === PAGE ? new Response(`<!DOCTYPE html><script>(${page})()</script>`, { headers: { 'content-type': 'text/html' } })
    : net.fetch(pathToFileURL(path.join(ROOT, new URL(request.url).pathname)).toString())));
  ipcMain.handle('job', () => ({ dir: path.resolve(dir), name, crop: crop ? +crop || 0.6 : 0 }));
  ipcMain.on('done', (_e, said, err) => {
    console.log(said || `${name}: ${err}`);
    app.exit(err ? 1 : 0);
  });
  new BrowserWindow({ show: false, webPreferences: { nodeIntegration: true, contextIsolation: false, backgroundThrottling: false } }).loadURL(PAGE);
});
