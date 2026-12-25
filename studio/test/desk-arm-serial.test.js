'use strict';
const test = require('node:test');
const assert = require('node:assert');

const load = () => import('../web/ui/desk-arm-serial.js');
const tick = () => new Promise((r) => setTimeout(r, 5));

// Stands in for a Web Serial port: say() is the Nano talking, sent is what it heard.
function fakePort() {
  const port = { sent: [], opened: null, closed: false };
  let out;
  const listen = () => { port.readable = new ReadableStream({ start(c) { out = c; } }); };
  port.open = async (options) => {
    port.opened = options;
    listen();
    port.writable = new WritableStream({ write(chunk) { port.sent.push(new TextDecoder().decode(chunk)); } });
  };
  port.close = async () => {
    if (port.readable?.locked || port.writable.locked) throw new TypeError('stream is locked'); // as Chromium does
    port.closed = true;
  };
  port.say = (text) => out.enqueue(new TextEncoder().encode(text));
  port.noise = () => { const old = out; listen(); old.error(new Error('FramingError')); };
  port.unplug = () => { port.readable = null; out.error(new Error('NetworkError')); };
  return port;
}

async function connected(extra = {}) {
  const { connectArm } = await load();
  const port = fakePort(), stops = [], notes = [];
  const pending = connectArm(port, { onStop: (m) => stops.push(m), onNote: (m) => notes.push(m), ...extra });
  await tick();
  port.say('READY\r\n');
  return { port, stops, notes, link: await pending };
}

test('lines are reassembled from any chunks, with CR and blanks dropped', async () => {
  const read = (await load()).createLineReader();
  assert.deepStrictEqual(read('REA'), []);
  assert.deepStrictEqual(read('DY\r\nE\n\r\nI2'), ['READY', 'E']);
  assert.deepStrictEqual(read('C\n'), ['I2C']);
});

test('nothing is sent before READY, then G, then frames', async () => {
  const { connectArm } = await load();
  const port = fakePort();
  const pending = connectArm(port, { onStop() {}, onNote() {} });
  await tick();
  port.say('\u0000junk\nREA');
  await tick();
  assert.deepStrictEqual(port.sent, []);
  port.say('DY\r\n');
  const link = await pending;
  link.send('S,1*00\n');
  await tick();
  assert.strictEqual(port.opened.baudRate, 115200);
  assert.deepStrictEqual(port.sent, ['G\n', 'S,1*00\n']);
  await link.close();
});

test('a later READY, I2C or unplugging stops the link once, says why and frees the port', async () => {
  const { MESSAGES } = await load();
  for (const [fail, message] of [
    [(p) => p.say('READY\r\n'), MESSAGES.restarted],
    [(p) => p.say('I2C\r\nREADY\r\n'), MESSAGES.i2c],
    [(p) => p.unplug(), MESSAGES.unplugged],
  ]) {
    const { port, stops, link } = await connected();
    fail(port);
    await tick();
    link.send('S,late*00\n');
    await tick();
    assert.deepStrictEqual(stops, [message]);
    assert.deepStrictEqual(port.sent, ['G\n']);
    assert.ok(port.closed);
  }
});

test('a rejected command and line noise do not stop the link', async () => {
  const { MESSAGES } = await load();
  const { port, stops, notes, link } = await connected();
  port.noise();
  await tick();
  port.say('E\r\n');
  await tick();
  assert.deepStrictEqual([stops, notes], [[], [MESSAGES.rejected]]);
  await link.close();
});

test('disconnecting closes the port without reporting a failure', async () => {
  const { port, stops, link } = await connected();
  await link.close();
  assert.ok(port.closed);
  assert.deepStrictEqual(stops, []);
});

test('no READY, I2C at start, cancelling and a busy port all fail clearly', async () => {
  const { connectArm, MESSAGES } = await load();
  const on = { onStop: () => assert.fail('never connected'), onNote() {} };
  const silent = fakePort();
  await assert.rejects(connectArm(silent, { ...on, readyMs: 10 }), { message: MESSAGES.silent });
  assert.ok(silent.closed);

  const noBoard = fakePort();
  const pending = assert.rejects(connectArm(noBoard, on), { message: MESSAGES.i2c });
  await tick();
  noBoard.say('I2C\r\n');
  await pending;
  assert.deepStrictEqual(noBoard.sent, []);

  // READY and a failure in the same chunk: never reported as connected
  const brief = fakePort();
  const failed = assert.rejects(connectArm(brief, on), { message: MESSAGES.i2c });
  await tick();
  brief.say('READY\r\nI2C\r\n');
  await failed;

  const stop = new AbortController(), waiting = fakePort();
  const cancelled = assert.rejects(connectArm(waiting, { ...on, signal: stop.signal }), /cancelled/);
  await tick();
  stop.abort();
  await cancelled;
  assert.ok(waiting.closed);

  const busy = { open: async () => { throw new Error('Failed to open serial port.'); } };
  await assert.rejects(connectArm(busy, on), { message: MESSAGES.busy });
});
