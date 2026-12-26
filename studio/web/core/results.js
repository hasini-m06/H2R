// Results page parsing: turns the files training and evaluation write into tables. Nothing is estimated:
// what a file does not say stays null and the page shows "not run yet".
// Classic script: attaches to globalThis.CR in the browser, module.exports in Node.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});

  const parseJsonl = (text) => text.split('\n').flatMap((line) => {
    try { const row = JSON.parse(line); return row && typeof row === 'object' ? [row] : []; } catch { return []; } // half-written last line
  });

  // shortcut: no quoted fields; so101_rounds.py writes numbers, labels and paths. Use a CSV parser if paths gain commas.
  function parseCsv(text) {
    const [head, ...rows] = text.trim().split(/\r?\n/).map((line) => line.split(','));
    return rows.map((r) => Object.fromEntries(head.map((k, i) => [k, r[i]])));
  }

  // Assisted only when the writer says so (framework/models/assisted.py, or record_front --assist's task name,
  // which covers its failures and untouched successes too), never guessed from a label.
  const isAssisted = (r) => r.assist === true || r.assisted === true || r.outcome === 'assisted_success'
    || String(r.task).startsWith('assisted_');

  // Rows of one run -> [{ name, split, learned: {ok, n} | null, assisted: {ok, n} | null }]. A rerun replaces its row.
  function score(rows, runOf, splitOf, keyOf) {
    const latest = new Map();
    for (const r of rows) latest.set(JSON.stringify([runOf(r), splitOf(r), isAssisted(r), keyOf(r)]), r);
    const out = new Map();
    for (const r of latest.values()) {
      const id = JSON.stringify([runOf(r), splitOf(r)]);
      if (!out.has(id)) out.set(id, { name: runOf(r), split: splitOf(r), learned: null, assisted: null });
      const kind = isAssisted(r) ? 'assisted' : 'learned';
      const s = (out.get(id)[kind] ||= { ok: 0, n: 0, cubes: 0, present: 0 });
      s.n += 1;
      s.ok += r.success === true ? 1 : 0;
      s.cubes += r.cubes_correct || 0;
      s.present += r.cubes_present || 0;
    }
    return [...out.values()];
  }

  const so101Scores = (rows) => score(rows,
    (r) => `${r.label} (seed ${r.seed}, ${r.visuals} visuals)`, (r) => r.split, (r) => r.episode);

  // Seed ranges: 20000s are the clip layouts, 22000-29999 their held-out variants, 30000+ picked by a judge.
  const seedSplit = (seed) => {
    if (seed >= 30000) return 'judge layout (seeds 30000+)';
    if (seed >= 22000) return 'held-out clips (seeds 22000-29999)';
    return seed >= 20000 ? 'clip layouts (seeds 20000-21999)' : 'new positions (seeds below 20000)';
  };

  // Run records (core/run-record.js) from data/runs. A file that cannot be used is listed with why, never dropped.
  async function loadRuns(list, get) {
    const runs = [], bad = [];
    for (const name of (await list('data/runs')).filter((f) => f.endsWith('.json'))) {
      let record;
      try { record = JSON.parse(await get(`data/runs/${name}`)); } catch { bad.push({ name, why: 'not valid JSON' }); continue; }
      // a copy under another name would count twice and point at another run's video
      const why = CR.runRecord.validate(record) || (name !== `${record.run_id}.json` && 'file name is not <run_id>.json');
      if (why) bad.push({ name, why }); else runs.push(record);
    }
    return { runs, bad };
  }

  const isReal = (r) => r.simulator === 'isaac' && !r.fixture;
  const badge = (r) => [r.simulator !== 'isaac' && 'FAKE SIM', r.fixture && 'SAMPLE'].filter(Boolean).join(' + ');

  // Real records -> one total per mode, task, policy kind and checkpoint, so different experiments never add up.
  // Every mode gets at least one entry; total null = not run yet. Fake and sample records are left out.
  function byMode(records) {
    return CR.runRecord.MODES.flatMap((mode) => {
      const groups = new Map();
      for (const r of records.filter((x) => isReal(x) && x.mode === mode)) {
        const key = JSON.stringify([r.task, r.policy.kind, r.checkpoint && r.checkpoint.sha256]);
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(r);
      }
      if (!groups.size) return [{ mode, label: mode, total: null }];
      return [...groups.values()].map((runs, i) => {
        const r = runs[0];
        const ckpt = runs.every(CR.runRecord.isProof) ? ` · checkpoint ${String(r.checkpoint.sha256).slice(0, 12)}`
          : groups.size > 1 ? ` · group ${i + 1}` : '';
        return { mode, label: `${mode} · ${r.task} · ${r.policy.kind}${ckpt}`, total: CR.runRecord.scoreboard(runs) };
      });
    });
  }

  // rows carry `model` (control | human); seeds as in isaac/groot/g1_pipeline.sh
  const g1Scores = (rows) => score(rows,
    (r) => {
      // a disturbed or stacking run of the same seeds is another experiment, not a rerun
      const task = String(r.task || '').replace(/^assisted_/, '');
      return `${r.model} model` + (task && task !== 'groot_sort' ? ` (${task})` : '');
    }, (r) => seedSplit(r.seed), (r) => r.seed);

  // The rows of the markdown table under a "## heading", or null when the section is missing.
  function mdTable(text, heading) {
    const section = text.split(/^## /m).find((s) => s.startsWith(heading));
    if (!section) return null;
    const rows = section.split('\n').filter((l) => l.startsWith('|') && !/^[|\s:-]+$/.test(l))
      .map((l) => l.replace(/^\||\|\s*$/g, '').split('|').map((c) => c.trim().replace(/`|\*\*/g, '')));
    return rows.length > 1 ? { head: rows[0], rows: rows.slice(1) } : null;
  }

  // Last status line a shell script printed (progress bars use \r).
  const lastLine = (text, prefix) => text.split(/[\r\n]+/).filter((l) => l.startsWith(prefix)).pop() || null;

  // Directory listing: JSON from the app, an HTML index from a plain web server.
  function parseListing(text) {
    try { return JSON.parse(text); } catch {
      return [...text.matchAll(/href="([^"?/]+)\/?"/g)].map((m) => decodeURIComponent(m[1])).filter((n) => n !== '..');
    }
  }

  CR.results = { seedSplit, loadRuns, isReal, badge, byMode, parseJsonl, parseCsv, so101Scores, g1Scores, mdTable, lastLine, parseListing };
  if (typeof module !== 'undefined') module.exports = CR;
})();
