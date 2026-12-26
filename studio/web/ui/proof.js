// Proof page: one saved run record -> what ran, its media, and which clip its layout came from. Built with
// textContent only. A model ID and "ASSIST OFF" are written only for a record that passes CR.runRecord.isProof.
(function () {
  const R = CR.results;
  const BASE = location.protocol === 'app:' ? '/repo/' : '../../';
  const COLOURS = { red: '#ff7067', blue: '#5b9dff', yellow: '#f2d94b' };
  const $ = (id) => document.getElementById(id);

  const get = async (rel) => {
    try {
      const res = await fetch(BASE + rel, { cache: 'no-store' });
      return res.ok ? await res.text() : null;
    } catch { return null; }
  };
  const list = async (rel) => { const t = await get(rel + '/'); return t === null ? [] : R.parseListing(t); };

  function el(tag, text, attrs = {}) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = text;
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  }
  const missing = (why) => el('p', why, { class: 'missing' });
  function facts(rows) {
    const dl = el('dl');
    for (const [k, v] of rows) dl.append(el('dt', k), el('dd', v));
    return dl;
  }

  // An image or video that is not on this machine says so instead of showing a broken box.
  function media(tag, rel, label, absent) {
    const fig = el('figure');
    if (!rel) { fig.append(el('figcaption', label), missing(absent)); return fig; }
    const broken = `recorded as ${decodeURIComponent(rel.split('/').pop())}, but the file is missing or cannot be shown here`;
    const node = el(tag, null, tag === 'img' ? { src: BASE + rel, alt: label } : { src: BASE + rel, controls: '', preload: 'metadata', 'aria-label': label });
    node.addEventListener('error', () => node.replaceWith(missing(broken)));
    fig.append(el('figcaption', label), node);
    return fig;
  }

  function proof(r) {
    const why = CR.runRecord.whyNotProof(r);
    const head = why.length
      ? el('p', `Not proof of the model: ${why.join('; ')}.`, { class: 'notice proof' })
      : facts([['model ID', `${r.policy.name} · ${r.checkpoint.name}`], ['checkpoint sha256', r.checkpoint.sha256], ['assist', 'ASSIST OFF']]);
    const git = r.git || {};
    const dirty = git.dirty === true ? 'DIRTY (uncommitted changes)' : git.dirty === false ? 'clean' : 'dirty flag not recorded';
    const shots = el('div', null, { class: 'media' });
    shots.append(
      media('img', r.camera_image && `data/runs/${encodeURIComponent(r.camera_image)}`, 'Robot camera frame, as the policy got it', 'no camera image for this run'),
      media('video', r.video && `data/runs/${encodeURIComponent(r.video)}`, `Run video${R.badge(r) ? ` (${R.badge(r)})` : ''}`, 'no video for this run'));
    $('proof').replaceChildren(head, facts([
      ['record', R.badge(r) ? `${R.badge(r)}: not evidence, left out of totals` : 'Isaac Sim record'],
      ['mode', r.mode === 'assisted' ? 'assisted (assist was ON)' : r.mode],
      ['task and seed', `${r.task} · ${r.seed} · ${R.seedSplit(r.seed)}`],
      ['git commit', `${git.sha || 'not recorded'} · ${dirty}`],
      ['arguments', Array.isArray(r.args) ? r.args.join(' ') : 'not recorded'],
      ['created', r.created || 'not recorded'],
    ]), shots);
  }

  // Top view from in front of the robot, so nothing is mirrored: robot at the top, its left (+x) on the right.
  function drawing(layout) {
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '-0.3 0 0.6 0.46');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Top view of the layout; the coordinates are listed beside it');
    const add = (tag, attrs, text) => {
      const node = svg.appendChild(document.createElementNS(NS, tag));
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text) node.textContent = text;
    };
    const note = { fill: '#899690', 'font-size': 0.018, 'font-family': 'monospace', 'text-anchor': 'middle' };
    add('text', { x: 0, y: 0.04, ...note }, 'ROBOT');
    add('text', { x: 0.21, y: 0.04, ...note }, "robot's left →");
    add('text', { x: 0, y: 0.445, ...note }, 'view from in front of the robot');
    for (const [kind, size] of [['bins', 0.066], ['cubes', 0.05]]) {
      for (const [colour, x, z] of layout[kind]) {
        add('rect', { x: x - size / 2, y: z - size / 2, width: size, height: size, stroke: COLOURS[colour] || '#899690',
          'stroke-width': 0.006, fill: kind === 'cubes' ? COLOURS[colour] || '#899690' : 'none' });
      }
    }
    return svg;
  }

  const places = (items) => (Array.isArray(items) && items.every((p) => Array.isArray(p) && Number.isFinite(p[1]) && Number.isFinite(p[2]))
    ? items : null);

  function trace(r) {
    const box = $('trace');
    const src = r.source;
    box.replaceChildren();
    if (!src) box.append(facts([['source clip', 'no human clip']]));
    else {
      const clip = typeof src.clip_id === 'string' && /^[\w.-]+$/.test(src.clip_id) ? src.clip_id : null;
      const flag = (v) => (v === true ? 'yes' : v === false ? 'no' : 'not recorded');
      box.append(el('p', 'Only the LAYOUT (where cubes and bins stand, and the pick order) came from this human clip, not the motion.', { class: 'notice' }),
        facts([['source clip', clip || 'clip ID not recorded'], ['source seed', String(src.source_seed ?? 'not recorded')],
          ['jittered', flag(src.jittered)], ['held-out', flag(src.held_out)]]),
        media('img', clip && `data/processed/video_task/previews/${encodeURIComponent(clip)}.png`, 'Clip preview (local file)', 'no preview for this clip on this machine'));
    }
    const cubes = places(r.layout.cubes), bins = places(r.layout.bins);
    if (!cubes || !bins) { box.append(missing('layout not recorded')); return; }
    const lines = [...cubes.map((p) => ['cube', ...p]), ...bins.map((p) => ['bin', ...p])]
      .map(([kind, colour, x, z]) => [`${colour} ${kind}`, `x ${x}, z ${z} m`]);
    const order = Array.isArray(r.layout.pick_order) ? r.layout.pick_order.join(' → ') : 'not recorded';
    box.append(drawing({ cubes, bins }), facts([...lines, ['pick order', order]]));
  }

  function show(r) {
    // a half-odd record must say so, not leave the last run's proof on screen
    for (const [draw, id] of [[proof, 'proof'], [trace, 'trace']]) {
      try { draw(r); } catch (e) { $(id).replaceChildren(missing(`could not show this record: ${e.message}`)); }
    }
  }

  R.loadRuns(list, get).then(({ runs, bad }) => {
    for (const b of bad) $('skipped').append(missing(`skipped ${b.name}: ${b.why}`));
    $('loading').textContent = runs.length ? `${runs.length} run records.` : 'No run records in data/runs yet.';
    if (!runs.length) return;
    runs.sort((a, b) => String(b.created).localeCompare(String(a.created))); // newest first
    const pick = $('pick');
    for (const r of runs) pick.append(el('option', [r.run_id, r.mode, R.badge(r)].filter(Boolean).join(' · '), { value: r.run_id }));
    pick.disabled = false;
    const wanted = new URLSearchParams(location.search).get('run');
    if (runs.some((r) => r.run_id === wanted)) pick.value = wanted;
    pick.addEventListener('change', () => show(runs.find((r) => r.run_id === pick.value)));
    show(runs.find((r) => r.run_id === pick.value));
  }).catch((e) => { $('loading').textContent = `Could not load runs: ${e.message}`; });
})();
