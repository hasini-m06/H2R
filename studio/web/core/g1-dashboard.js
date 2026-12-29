// Ranking and summary helpers for the compact, saved G1 Results dashboard data.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const number = (value) => value === null || value === undefined || value === '' || value === 'not measured'
    ? null : Number.isFinite(Number(value)) ? Number(value) : null;
  const compareNullableAsc = (a, b) => a == null ? (b == null ? 0 : 1) : b == null ? -1 : a - b;

  function rankEpisodes(episodes) {
    const seen = new Set();
    return episodes.filter((e) => e.task === 'sort' && e.completed_record === true
      && Number.isInteger(e.cubes_correct) && e.cubes_correct >= 0 && e.cubes_correct <= 3)
      .filter((e) => { const key = `${e.run}:${e.seed}`; if (seen.has(key)) return false; seen.add(key); return true; })
      .sort((a, b) => b.cubes_correct - a.cubes_correct
        || Number(b.full_sort) - Number(a.full_sort)
        || compareNullableAsc(a.drops, b.drops)
        || compareNullableAsc(a.falls, b.falls)
        || compareNullableAsc(a.retries, b.retries)
        || compareNullableAsc(a.completion_time_s, b.completion_time_s)
        || a.run.localeCompare(b.run) || a.seed - b.seed)
      .map((e, i) => ({ ...e, rank: i + 1 }));
  }

  function summarize(episodes, displayed) {
    const times = displayed.map((e) => number(e.completion_time_s)).filter((v) => v !== null);
    const total = (key) => {
      const values = displayed.map((e) => number(e[key]));
      return values.every((v) => v !== null) ? values.reduce((a, b) => a + b, 0) : null;
    };
    return {
      valid_episode_count: episodes.length,
      displayed_count: displayed.length,
      full_sort_count: displayed.filter((e) => e.full_sort === true).length,
      average_cubes_correct: displayed.length ? displayed.reduce((s, e) => s + e.cubes_correct, 0) / displayed.length : null,
      average_completion_time_s: times.length ? times.reduce((a, b) => a + b, 0) / times.length : null,
      completion_time_measured_count: times.length,
      total_drops: total('drops'), total_falls: total('falls'), total_retries: total('retries'),
      missing_metric_counts: Object.fromEntries(['drops', 'falls', 'retries'].map((k) => [k, displayed.filter((e) => number(e[k]) === null).length])),
      ranking: ['cubes_correct descending', 'full_sort descending', 'drops ascending', 'falls ascending', 'retries ascending', 'completion_time_s ascending', 'run and seed ascending'],
    };
  }

  CR.g1Dashboard = { number, rankEpisodes, summarize };
  if (typeof module !== 'undefined') module.exports = CR.g1Dashboard;
})();
