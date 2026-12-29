// CODE RED desktop app (Electron). Serves the project folder over a private app:// scheme, because
// Chromium refuses ES-module imports (Three.js) from file://, and opens the simulator in a native window.
const { app, BrowserWindow, Menu, dialog, ipcMain, net, protocol, session, shell } = require('electron');
const path = require('path');
const { pathToFileURL } = require('url');
const { runExport } = require('./dataset-export');
const { resolveRepo } = require('./repo-files');

const ROOT = path.resolve(__dirname, '..');
const PAGES = { workspaces: 'app://code-red/web/workspaces.html', simulator: 'app://code-red/web/simulation.html', pipeline: 'app://code-red/web/pipeline.html', mocap: 'app://code-red/web/mocap.html', teach: 'app://code-red/web/teach.html', humanArm: 'app://code-red/web/human-arm.html', dataset: 'app://code-red/web/dataset.html', deskArm: 'app://code-red/web/desk-arm.html', realArm: 'app://code-red/web/real-arm.html', results: 'app://code-red/web/results.html', proof: 'app://code-red/web/proof.html', h2r: 'app://code-red/web/h2r.html', humanoid: 'app://code-red/web/humanoid.html' };

protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } }]);

// Map app://code-red/<path> to a file under ROOT; anything resolving outside ROOT is refused.
function serve(request) {
  const rel = decodeURIComponent(new URL(request.url).pathname);
  if (rel.startsWith('/repo/')) { // results files outside studio/, allowlisted in repo-files.js
    const found = resolveRepo(path.dirname(ROOT), rel.slice('/repo/'.length));
    if (found.dir) return Response.json(found.dir);
    if (found.status) return new Response(null, { status: found.status });
    return net.fetch(pathToFileURL(found.file).toString());
  }
  const file = path.resolve(ROOT, '.' + rel);
  if (file !== ROOT && !file.startsWith(ROOT + path.sep)) return new Response('forbidden', { status: 403 });
  return net.fetch(pathToFileURL(file).toString());
}

function menu(win) {
  const go = (url) => () => win.loadURL(url);
  return Menu.buildFromTemplate([
    { label: 'View', submenu: [
      { label: 'Workspaces', accelerator: 'CmdOrCtrl+0', click: go(PAGES.workspaces) },
      { label: '1. Video (human-video pipeline)', accelerator: 'CmdOrCtrl+1', click: go(PAGES.pipeline) },
      { label: '2. 2D to 3D (body mocap)', accelerator: 'CmdOrCtrl+2', click: go(PAGES.mocap) },
      { label: '3. Robot (G1 simulator)', accelerator: 'CmdOrCtrl+3', click: go(PAGES.simulator) },
      { label: '4. Results (scores, videos, failures)', accelerator: 'CmdOrCtrl+4', click: go(PAGES.results) },
      { label: '5. Proof (model, commit, source clip)', accelerator: 'CmdOrCtrl+5', click: go(PAGES.proof) },
      { type: 'separator' },
      { label: 'Teach by demonstration (mocap → skill → sim)', accelerator: 'CmdOrCtrl+6', click: go(PAGES.teach) },
      { label: 'Human arm (move the robot with your arms)', accelerator: 'CmdOrCtrl+7', click: go(PAGES.humanArm) },
      { label: 'Dataset export (GR00T / Isaac Lab)', accelerator: 'CmdOrCtrl+8', click: go(PAGES.dataset) },
      { label: 'Desk arm (simulation copies your arm)', accelerator: 'CmdOrCtrl+9', click: go(PAGES.deskArm) },
      { label: 'Humanoid control (WASD walk section)', accelerator: 'CmdOrCtrl+Shift+8', click: go(PAGES.humanoid) },
      { label: 'Real arm (webcam mirroring + iPhone vision)', accelerator: 'CmdOrCtrl+Shift+9', click: go(PAGES.realArm) },
      { label: 'Vision + LiDAR (iPhone)', click: go(PAGES.h2r) },
      { type: 'separator' }, { role: 'reload' }, { role: 'togglefullscreen' }, { role: 'toggleDevTools' },
      { type: 'separator' }, { role: 'quit' },
    ] },
  ]);
}

// Open web links only; custom schemes must not start programs on this computer.
const openOutside = (url) => { if (/^https?:\/\//i.test(url)) shell.openExternal(url); };

function createWindow() {
  const win = new BrowserWindow({
    width: 1500, height: 950, backgroundColor: '#0d1012', title: 'CODE RED · H2R-Sort (synthetic)',
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, preload: path.join(__dirname, 'preload.js') },
  });
  // links between the two views stay in the app; anything else opens in the system browser
  win.webContents.setWindowOpenHandler(({ url }) => { openOutside(url); return { action: 'deny' }; });
  win.webContents.on('will-navigate', (e, url) => {
    if (!url.startsWith('app://code-red/')) { e.preventDefault(); openOutside(url); }
  });
  Menu.setApplicationMenu(menu(win));
  win.loadURL(PAGES.simulator);
}

// Dataset view's "Generate dataset" button. One export at a time; only our own pages may start it.
let exporting = null;
ipcMain.handle('dataset:export', async (event) => {
  if (!event.senderFrame || !event.senderFrame.url.startsWith('app://code-red/')) throw new Error('not allowed');
  if (exporting) throw new Error('an export is already running');
  const send = (msg) => { if (!event.sender.isDestroyed()) event.sender.send('dataset:progress', msg); };
  exporting = runExport(ROOT, { onProgress: send });
  try { return await exporting; } finally { exporting = null; }
});

// Real arm view's USB link (Web Serial): only our app origin can ask, and you pick the port when there are several.
async function choosePort(ports, webContents) {
  if (ports.length < 2) return ports.length ? ports[0].portId : ''; // '' = none: the page says so
  const { response } = await dialog.showMessageBox(BrowserWindow.fromWebContents(webContents), {
    type: 'question', title: 'Real arm', message: 'Which USB port is the arm on?',
    detail: 'The ESP32 usually shows as CP210x, CH340 or USB Serial.',
    buttons: [...ports.map((p) => (p.displayName ? `${p.portName}: ${p.displayName}` : p.portName)), 'Cancel'],
    defaultId: ports.length, cancelId: ports.length,
  });
  return response < ports.length ? ports[response].portId : '';
}

function allowSerial(ses) {
  ses.setPermissionCheckHandler((_wc, permission, origin) => {
    if (permission === 'serial') return /^app:\/\/code-red\/?$/.test(origin);
    return permission !== 'deprecated-sync-clipboard-read'; // everything else (camera too): Electron's own default
  });
  ses.on('select-serial-port', (event, ports, webContents, callback) => {
    event.preventDefault();
    choosePort(ports, webContents).then(callback, () => callback(''));
  });
}

app.whenReady().then(() => {
  protocol.handle('app', serve);
  allowSerial(session.defaultSession);
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
