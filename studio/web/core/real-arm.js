// Real arm: ESP32 + PCA9685 running hardware/metal_arm/esp_servo_cal. Channels 0 base, 1 shoulder, 2 elbow, 3 wrist,
// 4 gripper. The claw follows your hand inside fixed safety limits. No jam detection exists.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const { clawTarget, solve, SHOULDER_Y, LINKS } = CR.armFollow ?? require('./arm-follow.js').armFollow;
  // us/s, below the firmware's limit. The base is slower: its larger moves have made the servo board drop out.
  const SPEEDS = { slow: [100, 160, 160, 160, 200], fast: [200, 360, 360, 360, 360] };
  const LIMIT = [[500, 2500], [500, 2500], [500, 2500], [500, 2500], [1000, 2000]]; // the firmware's own
  const ORDER = [1, 2, 3, 0, 4], WAKE_MS = 1200, SETTLE_MS = 1000; // shoulder holds first
  const LOST_MS = 500; // no new hand position for this long: stop where it is
  // pose name -> the channels it saves
  const POSES = { centre: [0], straight: [1, 2, 3], rest: [1, 2, 3], open: [4], closed: [4] };
  const US_PER_RAD = 1000 / (Math.PI / 2); // nominal: 500..2500 us = 180 degrees
  // which way the pulse goes for: base to your right, then shoulder, elbow, wrist leaning forward (seen on this arm)
  const SIGN = [-1, -1, -1, 1];
  const YAW_MAX = Math.PI / 4; // short base cable
  const LEAN = [-0.6, 0.6]; // shoulder, radians from upright: keeps its load down
  const WRIST_SHARE = 0.9, FOLD_MAX = 1.5; // the elbow servo ends 90 degrees from straight
  const FLOOR = 1.1, LOWEST = 0.8; // 10 cm units above the table: lowest claw aimed at, lowest ever passed through
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  function missing(taught) {
    return Object.entries(POSES).filter(([name, chs]) => !chs.every((ch, i) =>
      Number.isInteger(taught?.[name]?.[i]) && taught[name][i] >= LIMIT[ch][0] && taught[name][i] <= LIMIT[ch][1])).map(([name]) => name);
  }

  // height of the lowest of elbow, wrist and claw tip, in 10 cm units above the table
  function lowest([, shoulder, elbow, wrist]) {
    let angle = 0, y = SHOULDER_Y, low = Infinity;
    [shoulder, elbow, wrist].forEach((turn, i) => { angle += turn; y += LINKS[i] * Math.cos(angle); low = Math.min(low, y); });
    return low;
  }

  const zero = (t) => [t.centre[0], ...t.straight]; // straight ahead and straight up
  const sign = (t, ch) => (ch === 0 && t.flipBase ? -SIGN[0] : SIGN[ch]);
  const toAngles = (t, us) => zero(t).map((z, ch) => ((us[ch] - z) * sign(t, ch)) / US_PER_RAD);
  // furthest forward turn this joint's servo can still make from straight
  const room = (t, ch) => Math.abs((SIGN[ch] > 0 ? LIMIT[ch][1] : LIMIT[ch][0]) - zero(t)[ch]) / US_PER_RAD;

  // your hand -> pulse per channel
  function pulses(t, { hand, closed }) {
    const maxFold = Math.min(FOLD_MAX, room(t, 2), room(t, 3) / WRIST_SHARE);
    const q = solve(clawTarget(hand, FLOOR), { maxFold, wristShare: WRIST_SHARE });
    let angles = [clamp(q.yaw, -YAW_MAX, YAW_MAX), clamp(q.shoulder, ...LEAN), q.elbow, q.wrist];
    while (lowest(angles) < FLOOR - 0.1 && angles[2] > 0) angles = [angles[0], angles[1], Math.max(0, angles[2] - 0.02), Math.max(0, angles[3] - 0.02 * WRIST_SHARE)];
    return [...angles.map((a, ch) => Math.round(clamp(zero(t)[ch] + a * sign(t, ch) * US_PER_RAD, ...LIMIT[ch]))), (closed ? t.closed : t.open)[0]];
  }

  // folded and compact: where it wakes, and where it goes before the power is cut
  const home = (t) => [t.centre[0], ...t.rest, t.open[0]];

  // what the firmware may ever do: the yaw limit, the servo range for the joints, the two claw positions
  const area = (t) => [[t.centre[0] - YAW_MAX * US_PER_RAD, t.centre[0] + YAW_MAX * US_PER_RAD].map(Math.round), LIMIT[1], LIMIT[2], LIMIT[3],
    [Math.min(t.open[0], t.closed[0]), Math.max(t.open[0], t.closed[0])]];

  // One small move towards goal: the arm joints arrive together, and it never dips to the table on the way.
  function step(t, at, goal, speed, dt) {
    const need = Math.max(1, ...[0, 1, 2, 3].map((ch) => Math.abs(goal[ch] - at[ch]) / (speed[ch] * dt)));
    const next = at.map((v, ch) => (ch === 4 ? v + clamp(goal[4] - v, -speed[4] * dt, speed[4] * dt) : v + (goal[ch] - v) / need));
    const low = lowest(toAngles(t, next));
    if (low >= LOWEST || low >= lowest(toAngles(t, at))) return next;
    const wrist = at[3] + clamp(zero(t)[3] - at[3], -speed[3] * dt, speed[3] * dt); // lift the claw first
    return [next[0], at[1], at[2], wrist, next[4]];
  }

  // port: a Web Serial port. Nothing moves until jog() or follow(). onStop(message) once, if the link stops being safe.
  async function connect(port, { onStop, now = () => performance.now(), readyMs = 6000 }) {
    await port.open({ baudRate: 115200 });
    const writer = port.writable.getWriter(), reader = port.readable.getReader(), encoder = new TextEncoder(), decoder = new TextDecoder();
    let ready = false, ended = false, rest = '', answered = () => {};
    const at = [null, null, null, null, null]; // last pulse sent; null = that servo has no signal
    let baseWas = null; // the base stays where it was when the power went; the other joints fall
    let taught = null, goal = null, goalEnds = Infinity, waking = 0, wokeAt = -Infinity, restedAt = 0, folding = false, paused = false, speed = SPEEDS.slow, last = now();
    const send = (line) => writer.write(encoder.encode(line + '\n')).catch(() => end('USB connection lost. Cut the servo power.'));

    // let go of the port, so Connect works again
    async function shut() {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
      writer.releaseLock();
      await port.close().catch(() => {});
    }
    function end(message) {
      if (ended) return;
      ended = true;
      shut().catch(() => {});
      if (ready) onStop(message);
    }
    (async () => {
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          const lines = (rest + decoder.decode(value, { stream: true })).split('\n');
          rest = lines.pop().slice(-200);
          for (const line of lines.map((l) => l.trim())) {
            const report = /^ready((?: \d+){5})$/.exec(line);
            if (report && !ready) {
              report[1].trim().split(' ').forEach((us, ch) => { at[ch] = Number(us) || null; }); // joints still powered from before
              ready = true;
              answered(true);
            } else if (line === 'ready' && !ready) answered(false);
            else if (ready && line === 'BOOT') end('The ESP32 restarted: every servo is off.');
            else if (ready && /CUT SERVO POWER|no PCA9685/.test(line)) end('CUT SERVO POWER NOW: the servo board stopped answering.');
          }
        }
      } catch { /* cancelled or unplugged */ }
      end('USB connection lost. Cut the servo power.');
    })();
    const wait = new Promise((resolve) => { answered = resolve; });
    const ask = setInterval(() => send('?'), 300);
    let giveUp;
    const ok = await Promise.race([wait, new Promise((r) => { giveUp = setTimeout(r, readyMs, null); })]);
    clearInterval(ask);
    clearTimeout(giveUp);
    if (!ok) {
      if (!ended) { ended = true; await shut(); }
      if (ok === false) throw new Error('The arm has older firmware. Switch servo power off and flash hardware/metal_arm/esp_servo_cal again.');
      throw new Error('No answer from the arm. Close other programs using this port and check the firmware.');
    }

    const go = (ch, us) => { at[ch] = us; send(`g ${ch} ${Math.round(us)}`); };
    // a joint now outside its area is let in, or the firmware would drive it back at its own full speed
    const limits = (list) => list.forEach(([lo, hi], ch) => {
      const us = Math.round(at[ch] ?? (ch === 0 ? baseWas : null) ?? lo);
      send(`L ${ch} ${Math.min(lo, us)} ${Math.max(hi, us)}`);
    });
    const off = () => { baseWas = at[0] ?? baseWas; goal = taught = null; folding = false; at.fill(null); send('x'); };
    const hold = () => { paused = true; goal = null; folding = false; send('h'); };

    return {
      at,
      setSpeed(name) { speed = SPEEDS[name] ?? SPEEDS.slow; },
      off,
      hold,
      get following() { return !!taught; },
      get paused() { return paused; },
      // teaching: move one joint. The first move of a joint is a full-speed jump. centre: once saved, keeps the base cable safe
      jog(ch, delta, from = 1500, centre = null) {
        if (ended) return;
        taught = goal = null;
        const span = YAW_MAX * US_PER_RAD, here = at[ch] ?? (ch === 0 ? baseWas : null) ?? from;
        const [lo, hi] = ch === 0 && centre !== null ? [centre - span, centre + span] : LIMIT[ch];
        const wanted = at[ch] === null ? here : here + delta;
        const us = clamp(clamp(wanted, Math.min(lo, here), Math.max(hi, here)), ...LIMIT[ch]); // already outside: only inwards
        send(`L ${ch} ${LIMIT[ch][0]} ${LIMIT[ch][1]}`);
        go(ch, us);
      },
      // wake folded one joint at a time, then accept wishes
      follow(poses) {
        if (ended || missing(poses).length) return false;
        taught = poses;
        goal = null;
        waking = at.includes(null) ? 0 : ORDER.length; // all powered already (after a pause): follow at once
        wokeAt = -Infinity;
        folding = false;
        paused = false;
        limits(area(poses));
        return true;
      },
      wish(cmd) { if (taught && !paused && waking >= ORDER.length && !folding) { goal = pulses(taught, cmd); goalEnds = now() + LOST_MS; } },
      // go back to the rest pose, then switch off. false = not possible yet, and everything stays powered
      fold(poses = taught) {
        if (ended || missing(poses).length || at.includes(null)) return false;
        taught = poses;
        waking = ORDER.length;
        paused = false;
        limits(area(poses));
        goal = home(poses);
        goalEnds = Infinity;
        folding = true;
        return true;
      },
      tick() {
        const time = now(), dt = Math.min((time - last) / 1000, 0.1);
        last = time;
        if (ended) return;
        send('k');
        if (!taught || paused) return;
        if (waking < ORDER.length) {
          if (time - wokeAt < WAKE_MS) return;
          const ch = ORDER[waking++], us = ch === 0 && baseWas !== null ? baseWas : home(taught)[ch];
          if (at[ch] === null) go(ch, us); // already powered joints are moved by the steps below
          wokeAt = time;
          if (waking === ORDER.length) { goal = home(taught); goalEnds = Infinity; }
          return;
        }
        if (time > goalEnds) goal = null; // your arm, the camera or the tracker is gone
        if (!goal) return;
        step(taught, at, goal, speed, dt).forEach((us, ch) => { if (at[ch] !== us) go(ch, us); });
        // the arm runs a little behind what was sent: let it arrive before the power goes
        if (!folding || at.some((us, ch) => Math.abs(us - goal[ch]) >= 0.5)) restedAt = time;
        else if (time - restedAt >= SETTLE_MS) off();
      },
      async close() {
        if (ended) return;
        await send('x');
        ended = true;
        await shut();
      },
    };
  }

  CR.realArm = { SPEEDS, LIMIT, LOWEST, POSES, missing, pulses, toAngles, lowest, home, area, step, connect };
  if (typeof module !== 'undefined') module.exports = CR;
})();
