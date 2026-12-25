// USB link to the real desk arm (Web Serial). Same handshake as link.py and the Nano sketch:
// opening the port resets the Nano, it says READY, we answer G, and only then does it obey pulses.
const BAUD = 115200, READY_MS = 5000;

export const MESSAGES = {
  silent: 'The Nano did not say READY. Check that this is the right port and that the arm firmware is on it.',
  i2c: 'The Nano cannot reach the servo board (PCA9685). Check SDA, SCL, VCC and GND, then connect again.',
  restarted: 'The Nano restarted. Check its power and USB cable, then connect again.',
  unplugged: 'The USB connection was lost. Check the cable, then connect again.',
  busy: 'Could not open that port. Close anything else using it (Arduino serial monitor, main.py) and try again.',
  rejected: 'The Nano rejected a command (noise on the cable, or a pulse outside its own limits).',
};

// Feed it text as it arrives; returns the lines completed so far.
export function createLineReader() {
  let rest = '';
  return (text) => {
    const lines = (rest + text).split('\n');
    rest = lines.pop().slice(-64); // a wrong device may never send a newline
    return lines.map((l) => l.trim()).filter(Boolean);
  };
}

// Resolves once the Nano is armed; throws a plain-words Error otherwise. After that onStop(message) is called at
// most once if the link fails (not after close()), and onNote(message) for a rejected command.
// Aborting `signal` closes the link at any point.
export async function connectArm(port, { onStop, onNote, signal, readyMs = READY_MS }) {
  try {
    await port.open({ baudRate: BAUD });
  } catch {
    throw new Error(MESSAGES.busy);
  }
  let accept, refuse;
  const ready = new Promise((resolve, reject) => { accept = resolve; refuse = reject; });
  const writer = port.writable.getWriter(), encoder = new TextEncoder(), decoder = new TextDecoder();
  const readLines = createLineReader();
  let reader = null, armed = false, live = false, ended = false, writing = false;

  function end(message) {
    if (ended) return;
    ended = true;
    clearTimeout(timer);
    if (!live) refuse(new Error(message || 'Connection cancelled.'));
    else if (message) onStop(message);
    reader?.cancel().catch(() => {}); // lets pump() finish, which closes the port
  }

  function send(text) {
    if (ended || writing) return; // still sending the last pose: skip this one, a newer one follows
    writing = true;
    writer.write(encoder.encode(text)).then(() => { writing = false; }, () => end(MESSAGES.unplugged));
  }

  function hear(line) {
    if (line === 'I2C') return end(MESSAGES.i2c);
    if (armed && line === 'READY') return end(MESSAGES.restarted);
    if (armed && line === 'E') return onNote(MESSAGES.rejected);
    if (armed || line !== 'READY') return; // boot noise
    clearTimeout(timer);
    armed = true;
    // not send(): the G must never be skipped, and frames must queue behind it
    writing = true;
    writer.write(encoder.encode('G\n')).then(() => {
      if (ended) return;
      writing = false;
      live = true;
      accept();
    }, () => end(MESSAGES.unplugged));
  }

  async function pump() {
    while (port.readable && !ended) {
      reader = port.readable.getReader();
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done || ended) break;
          for (const line of readLines(decoder.decode(value, { stream: true }))) if (!ended) hear(line);
        }
        reader.releaseLock();
        break;
      } catch { // line noise gives a fresh port.readable; an unplugged port has none
        reader.releaseLock();
      }
    }
    end(MESSAGES.unplugged);
    await writer.abort().catch(() => {});
    writer.releaseLock();
    await port.close().catch(() => {});
  }

  const timer = setTimeout(() => end(MESSAGES.silent), readyMs);
  const closed = pump();
  const close = () => { end(null); return closed; };
  signal?.addEventListener('abort', close);
  if (signal?.aborted) close();
  try {
    await ready;
  } catch (err) {
    await closed; // so that trying again finds the port free
    throw err;
  }
  return { send, close };
}
