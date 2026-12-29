// Demo-flow navigation, shared by every page: the numbered flow, the other pages, and a "Next" link.
(function () {
  const FLOW = [['pipeline', 'Video'], ['mocap', '2D to 3D'], ['simulation', 'Robot'], ['results', 'Results'], ['proof', 'Proof']];
  const MORE = [['teach', 'Teach'], ['human-arm', 'Human arm'], ['desk-arm', 'Desk arm'], ['real-arm', 'Real arm'], ['h2r', 'Vision + LiDAR'], ['dataset', 'Dataset export'], ['humanoid', 'Humanoid control']];
  const cubeMode = globalThis.CR?.cubeMode;
  const here = location.pathname.split('/').pop().replace(/\.html$/, '');

  function link([page, text]) {
    const a = document.createElement('a');
    a.href = `${page}.html`;
    a.textContent = text;
    if (page === here) a.setAttribute('aria-current', 'page');
    return a;
  }

  // In the page flow, not fixed: it can never cover page content.
  const nav = document.createElement('nav');
  nav.id = 'cr-nav';
  nav.setAttribute('aria-label', 'Demo flow');
  const steps = nav.appendChild(document.createElement('ol'));
  FLOW.forEach(([page, text], i) => steps.appendChild(document.createElement('li')).append(link([page, `${i + 1}. ${text}`])));
  const more = nav.appendChild(document.createElement('div'));
  more.append('more:', ...MORE.map(link));
  if (cubeMode) {
    const mode = document.createElement('label');
    mode.className = 'cube-mode';
    mode.title = 'Enable the four-cube Studio task. Studio uses seeded simulator positions; RGB-D reconstruction still requires an observed bin to claim a real target.';
    const toggle = document.createElement('input');
    toggle.type = 'checkbox';
    toggle.id = 'cr-include-fourth-cube';
    toggle.checked = cubeMode.includeFourthCube;
    const caption = document.createElement('span');
    caption.textContent = 'Include 4th Cube';
    const state = document.createElement('small');
    state.id = 'cr-cube-mode-status';
    const sync = (enabled) => {
      toggle.checked = enabled;
      state.textContent = enabled ? 'on · 4-cube mode' : 'off · 3-cube default';
    };
    sync(toggle.checked);
    toggle.addEventListener('change', () => {
      const snapshot = cubeMode.set(toggle.checked);
      sync(toggle.checked);
      window.dispatchEvent(new CustomEvent('cr-cube-mode-change', { detail: snapshot }));
    });
    mode.append(toggle, caption, state);
    nav.append(mode);
  }
  const at = FLOW.findIndex(([page]) => page === here);
  const [page, text] = FLOW[(at + 1) % FLOW.length]; // a page outside the flow (at = -1) goes to step 1
  const next = link([page, at === FLOW.length - 1 || at < 0 ? `Start: ${text} →` : `Next: ${text} →`]);
  next.className = 'next';
  nav.append(next);

  const style = document.createElement('style');
  style.textContent = `
    #cr-nav{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;padding:7px 16px;background:#111817;border-bottom:1px solid #2b3935;font:13px system-ui,sans-serif}
    #cr-nav ol{display:flex;flex-wrap:wrap;gap:4px;margin:0;padding:0;list-style:none}
    #cr-nav a{display:inline-block;color:#e8f0e9;text-decoration:none;padding:4px 9px;border:1px solid transparent;border-radius:4px}
    #cr-nav a:hover{border-color:#2b3935}
    #cr-nav a:focus-visible{outline:2px solid #72dfe0;outline-offset:1px}
    #cr-nav [aria-current]{background:#baf56c;color:#0a0d0d;font-weight:600}
    #cr-nav div{display:flex;flex-wrap:wrap;align-items:center;color:#899690;font-size:12px}
    #cr-nav div a{color:#899690;padding:2px 6px}
    #cr-nav div [aria-current]{color:#0a0d0d}
    #cr-nav .cube-mode{display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:3px 8px;border-left:1px solid #2b3935;color:#e8f0e9;font:12px monospace;white-space:nowrap}
    #cr-nav .cube-mode input{accent-color:#baf56c;margin:0}
    #cr-nav .cube-mode small{color:#899690;font-size:10px}
    #cr-nav .next{margin-left:auto;border-color:#72dfe0;color:#72dfe0}`;
  document.head.append(style);
  document.body.prepend(nav);
})();
