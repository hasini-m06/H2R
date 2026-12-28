import { webcam } from './arm-webcam.js';

const { realArm: R } = globalThis.CR;
const $ = (id) => document.getElementById(id);
const KEY = 'code-red.real-arm.poses';
const JOINTS = ['Base', 'Shoulder', 'Elbow', 'Wrist', 'Gripper'];
const LABELS = { centre: 'Base straight ahead', straight: 'Whole arm straight up, claw pointing at the ceiling', rest: 'Rest: folded at the shoulder, claw up (wakes and switches off here)',
  open: 'Claw open', closed: 'Claw closed, NOT straining' };
const FIRST = [1800, 1500, 1500, 1500, 1400]; // where a joint starts before you save anything: your origin from calibration.json

let taught = {}, arm = null, seen = false;
try { taught = JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch { /* a broken save: teach again */ }
const say = (text) => ($('arm-status').textContent = text);
// where a joint is first powered: its saved resting pose, else the middle
const rest = (ch) => [taught.centre?.[0], taught.rest?.[0], taught.rest?.[1], taught.rest?.[2], taught.open?.[0]][ch] ?? FIRST[ch];

function show() {
  JOINTS.forEach((_, ch) => ($('us' + ch).textContent = arm?.at[ch] == null ? 'off' : Math.round(arm.at[ch])));
  Object.keys(R.POSES).forEach((name) => ($('v-' + name).textContent = taught[name]?.join(', ') ?? 'not saved'));
  const todo = R.missing(taught);
  document.querySelectorAll('#joints button, #poses button, #off, #pause, #fold').forEach((b) => (b.disabled = !arm));
  $('go').disabled = !arm || !seen || todo.length > 0;
  $('go').title = todo.length ? 'Still to save: ' + todo.join(', ') : seen ? '' : 'Start the webcam first';
}

JOINTS.forEach((name, ch) => {
  const row = $('joints').insertRow();
  row.insertCell().textContent = name;
  const buttons = row.insertCell();
  for (const delta of [-50, -10, 10, 50]) {
    const b = buttons.appendChild(document.createElement('button'));
    b.textContent = delta > 0 ? '+' + delta : delta;
    b.setAttribute('aria-label', `${name} ${b.textContent}`);
    b.onclick = () => { arm.jog(ch, delta, rest(ch), taught.centre?.[0]); show(); };
  }
  row.insertCell().id = 'us' + ch;
});

for (const [name, channels] of Object.entries(R.POSES)) {
  const row = $('poses').insertRow();
  row.insertCell().textContent = LABELS[name];
  row.insertCell().id = 'v-' + name;
  const b = row.insertCell().appendChild(document.createElement('button'));
  b.textContent = 'Save';
  b.setAttribute('aria-label', 'Save ' + LABELS[name]);
  b.onclick = () => {
    const values = channels.map((ch) => arm.at[ch]);
    if (values.some((v) => v === null)) return say(`Move ${channels.map((ch) => JOINTS[ch]).join(', ')} first, then save.`);
    taught = { ...taught, [name]: values.map(Math.round) };
    localStorage.setItem(KEY, JSON.stringify(taught));
    say('Saved: ' + LABELS[name]);
    show();
  };
}

$('connect').onclick = async () => {
  try {
    const port = await navigator.serial.requestPort();
    say('Connecting...');
    arm = await R.connect(port, { onStop: (message) => { arm = null; $('connect').disabled = false; show(); say(message); } });
    $('connect').disabled = true;
    arm.setSpeed($('speed').value);
    say(arm.at.some((us) => us !== null) ? 'Connected. Some joints were still powered: they hold where they are.' : 'Connected. Nothing is moving.');
  } catch (err) {
    say(err.message);
  }
  show();
};
const off = () => { if (!arm) return; arm.off(); say('Servos off. The arm is limp.'); show(); };
$('off').onclick = off;
addEventListener('keydown', (e) => {
  if (e.key === 'Escape') return off();
  if (e.code !== 'Space' || e.repeat || !arm?.following) return;
  e.preventDefault(); // or a focused button would be pressed too
  (arm.paused ? $('go') : $('pause')).click();
});
addEventListener('keyup', (e) => e.code === 'Space' && arm?.following && e.preventDefault());
$('go').onclick = () => { if (arm.follow(taught)) say('Waking one joint at a time, shoulder first. Then it follows you.'); };
$('pause').onclick = () => { arm.hold(); say('Holding. Press Space or "Start following" to go on.'); };
$('fold').onclick = () => say(arm.fold(taught) ? 'Folding, then switching off.' : 'Cannot fold: save every pose and power every joint first. The arm stays powered.');

const start = webcam($('video'), $('overlay'), (text) => ($('status').textContent = text), (command) => {
  seen = true;
  if (!command) return; // lost: the arm stops where it is after half a second
  $('side').value = command.hand.x;
  $('lift').value = command.hand.y;
  arm?.wish(command);
});
$('speed').onchange = () => arm?.setSpeed($('speed').value);
$('flip').checked = !!taught.flipBase;
$('flip').onchange = () => {
  if (arm?.following) $('pause').click(); // never swing to the other side while it follows
  taught = { ...taught, flipBase: $('flip').checked };
  localStorage.setItem(KEY, JSON.stringify(taught));
};
$('cam').onclick = start;
$('neutral').onclick = start.setNeutral;
setInterval(() => { arm?.tick(); show(); }, 100);
show();
