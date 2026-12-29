// Adds the compact top-30 selector inside Results' existing Scores section.
(function () {
  const BASE = location.protocol === 'app:' ? '/repo/' : '../../';
  const host = document.getElementById('g1-top30');
  const number = (v, digits = 2) => v === null || v === undefined ? 'N/A' : Number(v).toFixed(digits);
  const node = (tag, text, attrs = {}) => {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const metric = (label, value) => {
    const item = node('div', undefined, { class: 'g1-result-metric' });
    item.append(node('span', label), node('strong', value));
    return item;
  };
  const avg = (key) => {
    const vals = episodes.map((e) => e[key]).filter((v) => Number.isFinite(v));
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  };
  let episodes = [];
  function renderSelected() {
    const selected = episodes[Number(host.querySelector('select').value)];
    const details = host.querySelector('.g1-result-details');
    details.replaceChildren();
    const compared = (label, value, mean, precision = 2, suffix = '') => {
      const line = node('div', undefined, { class: 'g1-result-row' });
      line.append(node('span', label), node('strong', value === null ? 'N/A' : `${number(value, precision)}${suffix}`),
        node('small', mean === null ? 'top 30 avg: N/A' : `top 30 avg: ${number(mean, precision)}${suffix}`));
      details.append(line);
    };
    details.append(node('div', `Rank ${selected.rank} · ${selected.episode_id}`, { class: 'g1-result-title' }));
    details.append(node('p', `${selected.policy_type} · ${selected.outcome}`, { class: 'g1-result-subtitle' }));
    details.append(node('p', `Layout: ${selected.layout_id ?? 'N/A'} · Seed: ${selected.seed ?? 'N/A'} · Source: ${selected.run}`, { class: 'g1-result-meta' }));
    compared('Cubes sorted', selected.cubes_correct, avg('cubes_correct'), 2, ' / 3');
    compared('Completion time', selected.completion_time_s, avg('completion_time_s'), 2, ' s');
    for (const [key, label] of [['drops', 'Drops'], ['falls', 'Falls'], ['retries', 'Retries']]) compared(label, selected[key], avg(key), 2);
    details.append(node('p', `Full sort: ${selected.full_sort === null ? 'N/A' : selected.full_sort ? 'Yes' : 'No'} · Failure reason: ${selected.failure_reason || 'N/A'}`, { class: 'g1-result-meta' }));
  }
  Promise.all(['results/dashboard/summary.json', 'results/dashboard/top_30.json'].map(async (path) => {
    const res = await fetch(BASE + path, { cache: 'no-store' });
    if (!res.ok) throw new Error('saved evaluation summary unavailable');
    return res.json();
  })).then(([summary, data]) => {
    episodes = data.episodes;
    host.replaceChildren(node('h3', 'G1 sorting · best recorded episodes'));
    const overview = node('div', undefined, { class: 'g1-result-overview' });
    overview.append(metric('Valid episodes', String(summary.valid_episode_count)), metric('Full sorts · top 30', String(summary.full_sort_count)),
      metric('Avg cubes · top 30', number(summary.average_cubes_correct)), metric('Avg time · measured', summary.average_completion_time_s === null ? 'N/A' : `${number(summary.average_completion_time_s)} s`),
      metric('Drops / falls / retries', [summary.total_drops, summary.total_falls, summary.total_retries].map((v) => v === null ? 'N/A' : v).join(' / ')));
    const selectorRow = node('div', undefined, { class: 'g1-result-select-row' });
    selectorRow.append(node('label', 'Episode', { for: 'g1-episode-select' }));
    const select = selectorRow.appendChild(node('select', undefined, { id: 'g1-episode-select', 'aria-label': 'Select G1 sorting episode' }));
    episodes.forEach((e, i) => select.append(node('option', `Rank ${e.rank} · ${e.episode_id} · ${e.outcome}`, { value: String(i) })));
    const details = node('div', undefined, { class: 'g1-result-details', 'aria-live': 'polite' });
    host.append(overview, selectorRow, details);
    select.addEventListener('change', renderSelected);
    renderSelected();
  }).catch(() => host.replaceChildren(node('p', 'Saved G1 episode summaries are unavailable.', { class: 'missing' })));
})();
