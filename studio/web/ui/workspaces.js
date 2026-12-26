// Overview evidence is read only from the explicit repository allowlist; no sensor connections are created.
(() => {
  const BASE = location.protocol === 'app:' ? '/repo/' : '../../';
  const $ = (id) => document.getElementById(id);
  const repoHref = (path) => BASE + path.split('/').map(encodeURIComponent).join('/');

  for (const link of document.querySelectorAll('[data-repo-link]')) link.href = repoHref(link.dataset.repoLink);

  async function get(path) {
    try {
      const response = await fetch(repoHref(path), { cache: 'no-store' });
      return response.ok ? await response.text() : null;
    } catch { return null; }
  }

  async function list(path, id) {
    const box = $(id);
    try {
      const response = await fetch(`${repoHref(path)}/`, { cache: 'no-store' });
      if (!response.ok) throw new Error('not available');
      const names = await response.json();
      if (!Array.isArray(names) || !names.length) throw new Error('no files recorded');
      box.replaceChildren();
      for (const name of names.filter((value) => typeof value === 'string' && /^[\w.-]+$/.test(value))) {
        const item = document.createElement('li');
        const link = document.createElement('a'); link.href = repoHref(`${path}/${name}`); link.textContent = name;
        item.append(link); box.append(item);
      }
      if (!box.childElementCount) throw new Error('no files recorded');
    } catch {
      const item = document.createElement('li'); item.className = 'empty'; item.textContent = 'No readable records in this checkout.';
      box.replaceChildren(item);
    }
  }

  void list('docs/evidence/g1_humanoid/training/gr00t_vram_trials', 'training-files');
  void list('docs/evidence/g1_humanoid/eval', 'evaluation-files');
  void get('docs/evidence/README.md').then((text) => {
    $('training-summary').textContent = text || 'Evidence summary unavailable in this checkout.';
  });
})();
