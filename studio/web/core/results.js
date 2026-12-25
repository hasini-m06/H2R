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

  // rows carry `model` (control | human); seeds as in isaac/groot/g1_pipeline.sh
  const g1Scores = (rows) => score(rows,
    (r) => {
      // a disturbed or stacking run of the same seeds is another experiment, not a rerun
      const task = String(r.task || '').replace(/^assisted_/, '');
      return `${r.model} model` + (task && task !== 'groot_sort' ? ` (${task})` : '');
    }, (r) => (r.seed >= 22000 ? 'held-out clips (seeds 22000-22013)' : 'new positions (seeds 9000-9015)'), (r) => r.seed);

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

  CR.results = { parseJsonl, parseCsv, so101Scores, g1Scores, mdTable, lastLine, parseListing };
  if (typeof module !== 'undefined') module.exports = CR;
})();
