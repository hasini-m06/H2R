// Results page: reads the repo files through app://code-red/repo/ (or, over http from the repo root, by relative
// path) and builds the tables with textContent only, so file contents are never parsed as HTML.
(function () {
  const R = CR.results;
  const BASE = location.protocol === 'app:' ? '/repo/' : '../../';
  const NOT_RUN = 'not run yet';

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
  const missing = (why = NOT_RUN) => el('p', why, { class: 'missing' });

  function table(caption, head, rows) {
    const wrap = el('div', null, { class: 'tablewrap', tabindex: '0', role: 'region', 'aria-label': caption });
    const t = wrap.appendChild(el('table'));
    t.appendChild(el('caption', caption));
    const tr = t.appendChild(el('thead')).appendChild(el('tr'));
    for (const h of head) tr.appendChild(el('th', h, { scope: 'col' }));
    const body = t.appendChild(el('tbody'));
    for (const row of rows) {
      const line = body.appendChild(el('tr'));
      row.forEach((c, i) => line.appendChild(el(i ? 'td' : 'th', c, i ? {} : { scope: 'row' })));
    }
    return wrap;
  }

  const fmt = (s, cubes) => (!s ? NOT_RUN : `${s.ok}/${s.n}` + (cubes ? ` full sorts, ${s.cubes}/${s.present} cubes` : ''));
  function scores(box, caption, rows, cubes) {
    if (!rows.length) { box.append(el('h3', caption), missing()); return; }
    box.append(table(caption, ['run', 'split', 'learned (model alone)', 'assisted'],
      rows.map((r) => [r.name, r.split, fmt(r.learned, cubes), fmt(r.assisted, cubes)])));
  }

  const cubeText = (c) => `${c.color}: ${c.label || (c.outcome === 'sorted' ? 'sorted' : 'failed (no label)')}`;

  async function runs() {
    const box = document.getElementById('runs');
    const { runs: all, bad } = await R.loadRuns(list, get);
    const totals = (t) => (t ? [String(t.runs), `${t.sorted}/${t.cubes}`, String(t.drops), String(t.retries), 'N/A (fixed base)', `${t.time_s} s`]
      : [NOT_RUN, '—', '—', '—', 'N/A (fixed base)', '—']);
    box.append(table('Scoreboard: real Isaac records only; modes, tasks, policies and checkpoints are never added together (simulated time)',
      ['mode', 'runs', 'cubes sorted', 'drops', 'retries', 'falls', 'time'],
      R.byMode(all).map((g) => [g.label, ...totals(g.total)])));
    if (all.length) {
      const wrap = table('Runs and per-cube failure labels', ['run', 'counted', 'mode', 'seed', 'cubes', 'time'],
        all.map((r) => [r.run_id, R.badge(r) ? `no: ${R.badge(r)}` : 'yes', r.mode, `${r.seed} · ${R.seedSplit(r.seed)}${r.source && r.source.held_out ? ' · held-out clip' : ''}`,
          r.cubes.map(cubeText).join('; '), `${r.time_s} s`]));
      wrap.querySelectorAll('tbody th').forEach((th) => {
        th.replaceChildren(el('a', th.textContent, { href: `proof.html?run=${encodeURIComponent(th.textContent)}` }));
      });
      box.append(wrap);
    } else box.append(missing('no run records in data/runs yet'));
    for (const b of bad) box.append(missing(`skipped ${b.name}: ${b.why}`));
  }

  async function so101() {
    const box = document.getElementById('so101');
    const text = await get('data/so101/eval_results.jsonl');
    scores(box, 'SO-101 evaluation by split (successes / episodes)', R.so101Scores(R.parseJsonl(text || '')), false);
    const csv = await get('data/so101/loop/rounds.csv');
    const rounds = csv ? R.parseCsv(csv) : [];
    if (!rounds.length) { box.append(el('h3', 'SO-101 training rounds'), missing()); return; }
    box.append(table('SO-101 training rounds, model alone ("final" rows use a seed no decision has seen)',
      ['round', 'steps', 'demos', 'in', 'wide', 'out', 'total', 'seed'],
      rounds.map((r) => [r.round, r.steps, r.demos, r.in, r.wide, r.out, `${r.total}/${r.episodes}`, r.seed])));
  }

  async function g1() {
    const rows = [];
    for (const model of ['control', 'human']) {
      const dir = `data/g1/run1/eval/${model}`;
      for (const name of await list(dir)) {
        if (!/^front_.*\.json$/.test(name)) continue;
        try { rows.push(...JSON.parse(await get(`${dir}/${name}`)).map((r) => ({ ...r, model }))); } catch { /* half written */ }
      }
    }
    scores(document.getElementById('g1'), 'G1 evaluation by split (seeds 9000+ new positions, 22000+ held-out, 30000+ judge layouts)', R.g1Scores(rows), true);
  }

  async function status() {
    const box = document.getElementById('status');
    for (const [name, rel, prefix] of [['SO-101 unattended loop', 'data/so101/loop/loop.log', 'LOOP '], ['G1 pipeline', 'data/g1/pipeline.log', 'g1_pipeline']]) {
      const text = await get(rel);
      box.append(el('h3', name), el('p', (text && R.lastLine(text, prefix)) || NOT_RUN, { class: 'log' }));
    }
  }

  async function videos() {
    const box = document.getElementById('videos');
    const loop = (await list('data/so101/loop/eval')).map((label) => [`SO-101 ${label}`, `data/so101/loop/eval/${label}/videos`]);
    let found = 0;
    for (const [title, dir] of [...loop, ['G1 control model', 'data/g1/run1/eval/control/videos'], ['G1 human model', 'data/g1/run1/eval/human/videos']]) {
      const files = (await list(dir)).filter((f) => f.endsWith('.mp4'));
      if (!files.length) continue;
      found += files.length;
      const group = box.appendChild(el('details'));
      group.appendChild(el('summary', `${title}: ${files.length} videos (simulator renders)`));
      const grid = group.appendChild(el('div', null, { class: 'videos' }));
      for (const f of files) {
        const fig = grid.appendChild(el('figure'));
        fig.append(el('video', null, { controls: '', preload: 'none', src: `${BASE}${dir}/${encodeURIComponent(f)}`, 'aria-label': `${title}, ${f}` }), el('figcaption', f));
      }
    }
    if (!found) box.append(missing());
  }

  async function knowledge() {
    const box = document.getElementById('knowledge');
    const text = await get('framework/tasks/cube_sort_knowledge.json');
    if (!text) { box.append(missing('not available')); return; }
    try {
      box.append(table('Cube sort task knowledge (framework/tasks/cube_sort_knowledge.json)', ['setting', 'value'],
        Object.entries(JSON.parse(text)).map(([k, v]) => [k, typeof v === 'object' ? JSON.stringify(v) : String(v)])));
    } catch { box.append(missing('file is not valid JSON')); }
  }

  async function failures() {
    const box = document.getElementById('failures');
    const text = await get('docs/JOURNEY.md');
    if (text === null) {
      document.getElementById('unreachable').hidden = false;
      box.append(missing('not available'));
      return;
    }
    const t = R.mdTable(text, 'Failures');
    box.append(t ? table('Failures and lessons (docs/JOURNEY.md)', t.head, t.rows) : missing('no failures table in docs/JOURNEY.md'));
  }

  Promise.all([runs(), so101(), g1(), status(), videos(), knowledge(), failures()])
    .then(() => { document.getElementById('loading').textContent = `Loaded ${new Date().toLocaleTimeString()}. Reload to refresh.`; })
    .catch((e) => { document.getElementById('loading').textContent = `Could not load results: ${e.message}`; });
})();
