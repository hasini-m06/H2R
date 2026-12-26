// Shared H2R Studio shell. It moves the existing page content into a common
// frame; page-specific controls and their data/stream owners remain untouched.
(() => {
  const pages = {
    workspaces: ['Overview', 'H2R Studio', 'A concise view of the project and its available workspaces.'],
    'human-arm': ['Human Motion', 'Live · Human Motion', 'Webcam tracking and the existing simulated robot view.'],
    h2r: ['Vision + LiDAR', 'Live · Vision + LiDAR', 'iPhone RGB, available depth-derived detections, and coordinate status.'],
    dataset: ['Dataset', 'Learning · Dataset', 'Inspect demonstrations and the existing dataset export workflow.'],
    results: ['Evaluation', 'Learning · Evaluation', 'Review saved runs, training records, and evaluation evidence.'],
    simulation: ['Rollouts', 'Learning · Rollouts', 'Run and review episodes in the existing scripted G1 simulation.'],
    teach: ['Teach by Demonstration', 'Project tools', 'Capture and review the existing local demonstration workflow.'],
    mocap: ['Body Tracking', 'Project tools', 'Review the existing video-to-body tracking tools.'],
    'desk-arm': ['Desk Arm', 'Project tools', 'Open the existing desk-arm simulation and tracking view.'],
    pipeline: ['Human-to-Robot Pipeline', 'Project tools', 'Explore the existing video-to-robot supervision prototype.'],
    recordings: ['Evidence Recorder', 'Project tools', 'Create and inspect the existing synthetic evidence recordings.'],
    proof: ['Run Proof', 'Project tools', 'Inspect provenance for saved simulation runs.'],
  };
  const current = location.pathname.split('/').pop().replace(/\.html$/, '') || 'workspaces';
  const pageForLocation = () => current === 'h2r' && location.hash === '#pick-sort'
    ? ['Pick & Sort', 'Live · Pick & Sort', 'LiDAR-backed cube detections and the existing non-actuating sort preview.']
    : (pages[current] || [document.title || 'Workspace', 'H2R Studio', '']);
  const page = pageForLocation();
  const main = document.querySelector('body > main');
  if (!main || document.getElementById('studio-shell')) return;

  const style = document.createElement('style');
  style.textContent = `
    :root{color-scheme:dark;--studio-bg:#0b1018;--studio-panel:#111925;--studio-panel2:#172130;--studio-line:#263447;--studio-ink:#e8edf5;--studio-muted:#91a0b4;--studio-blue:#82b7ff;--studio-purple:#b9a2ff;--studio-green:#82d7a4;--studio-amber:#f0c979}
    body{background:var(--studio-bg)!important;color:var(--studio-ink)!important;font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif!important}
    #studio-shell{min-height:100vh;display:grid;grid-template-columns:248px minmax(0,1fr)}
    #studio-sidebar{position:sticky;top:0;height:100vh;overflow:auto;padding:22px 14px 18px;background:#0e1520;border-right:1px solid var(--studio-line);z-index:20}
    .studio-brand{display:flex;align-items:center;gap:11px;padding:2px 10px 24px;color:var(--studio-ink);text-decoration:none}
    .studio-mark{display:grid;place-items:center;width:34px;height:34px;border-radius:10px;background:#1b2b43;color:var(--studio-blue);font-weight:800;letter-spacing:-.06em}
    .studio-brand strong{display:block;font-size:14px;letter-spacing:.04em}.studio-brand small{display:block;margin-top:1px;color:var(--studio-muted);font-size:10px;letter-spacing:.13em;text-transform:uppercase}
    .studio-group{margin:0 0 22px}.studio-group-label{padding:0 10px 8px;color:#718198;font-size:10px;font-weight:700;letter-spacing:.15em;text-transform:uppercase}
    .studio-nav{display:grid;gap:3px}.studio-nav a{display:flex;align-items:center;gap:11px;min-height:40px;padding:8px 10px;border:1px solid transparent;border-radius:8px;color:#aab7c9;text-decoration:none;font-size:13px;font-weight:550;transition:background .15s,border-color .15s,color .15s}
    .studio-nav a:hover{background:#172130;color:var(--studio-ink)}.studio-nav a[aria-current=page]{background:#1a2a40;border-color:#263b58;color:#dcebff;box-shadow:inset 2px 0 var(--studio-blue)}
    .studio-icon{display:grid;place-items:center;width:20px;height:20px;color:#8294ad;font-size:14px}.studio-nav a[aria-current=page] .studio-icon{color:var(--studio-blue)}
    .studio-sidebar-foot{margin:28px 8px 0;padding:12px 10px;border-top:1px solid #202c3c;color:#74849b;font-size:11px;line-height:1.55}
    #studio-work{min-width:0}.studio-topbar{display:flex;align-items:center;gap:14px;min-height:58px;padding:0 clamp(18px,3vw,42px);border-bottom:1px solid var(--studio-line);background:#0d141e}
    .studio-menu{display:none;width:38px;height:36px;padding:0;border:1px solid var(--studio-line);border-radius:8px;background:var(--studio-panel);color:var(--studio-ink);font-size:18px}
    .studio-crumb{color:#8494aa;font-size:11px;letter-spacing:.04em}.studio-crumb span{margin:0 8px;color:#4e6079}.studio-crumb b{color:#c8d4e4;font-weight:600}
    .studio-page-head{display:block!important;align-items:initial!important;justify-content:initial!important;gap:0!important;margin:0!important;padding:24px clamp(18px,3vw,42px) 16px}.studio-page-head h1{margin:0;color:var(--studio-ink);font-size:clamp(22px,2vw,29px);font-weight:650;letter-spacing:-.035em;line-height:1.2}.studio-page-head p{margin:7px 0 0;color:var(--studio-muted);font-size:13px}
    .studio-content{min-width:0;padding:0 clamp(18px,3vw,42px) 38px}.studio-content>main{width:100%;max-width:none!important;margin:0!important;padding:0!important}
    .studio-content h1{color:var(--studio-ink)}.studio-content h2,.studio-content h3{color:#d8e2ef}
    .studio-content a{color:var(--studio-blue)}.studio-content button,.studio-content input,.studio-content select,.studio-content textarea{border-radius:7px}
    .studio-content .card,.studio-content .tile,.studio-content .panel,.studio-content .box{background:var(--studio-panel);border-color:var(--studio-line);border-radius:10px}
    .studio-content .metric,.studio-content .stat{background:var(--studio-panel2);border-color:var(--studio-line);border-radius:8px}
    .studio-content button.primary,.studio-content .btn.primary{background:#233d5e!important;border-color:#31547d!important;color:#e6f1ff!important}
    .studio-content button:not(.primary):not(.danger),.studio-content .btn:not(.primary){background:var(--studio-panel2);border-color:var(--studio-line);color:var(--studio-ink)}
    .studio-content input,.studio-content select,.studio-content textarea{background:#0e1520;border-color:var(--studio-line);color:var(--studio-ink)}
    .studio-content table{border-color:var(--studio-line)}.studio-content th{color:#aab7c9}.studio-content td{color:#c1ccda}
    .studio-content .notice{border-color:#51462e;background:#1a1913;color:#dbc894;border-radius:8px}
    .studio-content .scope-details{margin:0 0 14px;padding:0 2px;color:var(--studio-muted);font-size:12px}.studio-content .scope-details summary{cursor:pointer;color:#aab7c9;font-size:11px}.studio-content .scope-details p{max-width:1000px;margin:9px 0 0;color:var(--studio-muted);line-height:1.55}
    body.studio-pick-sort .studio-content .lower{grid-template-columns:minmax(0,1fr)!important}
    body.studio-pick-sort .studio-content .lower>section:first-child,body.studio-pick-sort .studio-content .subgrid{display:none}
    body.studio-pick-sort .studio-content #pick-sort{scroll-margin-top:20px}
    .studio-content :focus-visible{outline:2px solid var(--studio-blue);outline-offset:2px}
    .studio-content>main>header:has(.links){display:none}.studio-content>main>header>a,.studio-content>main>header>span a{display:none}
    .studio-overlay{display:none}
    @media(max-width:900px){#studio-shell{grid-template-columns:210px minmax(0,1fr)}#studio-sidebar{padding-left:10px;padding-right:10px}}
    @media(max-width:680px){#studio-shell{display:block}#studio-sidebar{position:fixed;left:0;top:0;width:min(288px,84vw);transform:translateX(-105%);transition:transform .2s ease;box-shadow:16px 0 40px #0007}body.studio-nav-open #studio-sidebar{transform:translateX(0)}.studio-overlay{position:fixed;inset:0;background:#050912a8;z-index:19}body.studio-nav-open .studio-overlay{display:block}.studio-menu{display:block}.studio-page-head{padding-top:19px}.studio-content{padding-bottom:26px}}
    @media(prefers-reduced-motion:reduce){#studio-sidebar,.studio-nav a{transition:none}}
  `;
  document.head.append(style);

  const shell = document.createElement('div'); shell.id = 'studio-shell';
  const sidebar = document.createElement('aside'); sidebar.id = 'studio-sidebar'; sidebar.setAttribute('aria-label', 'H2R Studio navigation');
  const brand = document.createElement('a'); brand.className = 'studio-brand'; brand.href = 'workspaces.html';
  brand.innerHTML = '<span class="studio-mark" aria-hidden="true">H2</span><span><strong>H2R STUDIO</strong><small>CodeRed · PS-02</small></span>';
  sidebar.append(brand);
  const nav = document.createElement('nav'); nav.className = 'studio-nav-root'; nav.setAttribute('aria-label', 'Main navigation');
  const groups = [
    ['H2R Studio', [['workspaces','Overview','⌂']]],
    ['Live', [['human-arm','Human Motion','◎'],['h2r','Vision + LiDAR','◉'],['h2r#pick-sort','Pick & Sort','◇']]],
    ['Learning', [['dataset','Dataset','▤'],['results#h-status','Training','↗'],['results#h-scores','Evaluation','◷'],['simulation','Rollouts','▷']]],
    ['Project tools', [['teach','Teach','✳'],['mocap','Body Tracking','◌'],['desk-arm','Desk Arm','⌁'],['pipeline','Pipeline','⇄'],['recordings','Evidence Recorder','◉'],['proof','Run Proof','✓']]],
  ];
  for (const [label, entries] of groups) {
    const section = document.createElement('section'); section.className = 'studio-group';
    const heading = document.createElement('div'); heading.className = 'studio-group-label'; heading.textContent = label; section.append(heading);
    const links = document.createElement('div'); links.className = 'studio-nav';
    for (const [route, text, icon] of entries) {
      const [name, hash] = route.split('#'); const a = document.createElement('a'); a.href = `${name}.html${hash ? `#${hash}` : ''}`;
      a.target = '_self';
      a.innerHTML = `<span class="studio-icon" aria-hidden="true">${icon}</span><span>${text}</span>`;
      const active = isActive(name, hash);
      if (active) a.setAttribute('aria-current', 'page');
      links.append(a);
    }
    section.append(links); nav.append(section);
  }
  sidebar.append(nav);
  function isActive(name, hash) {
    if (name !== current) return false;
    if (current === 'h2r') return hash ? location.hash === `#${hash}` : location.hash !== '#pick-sort';
    if (current === 'results') return location.hash ? location.hash === `#${hash}` : hash === 'h-scores';
    return !hash;
  }
  function updateActive() {
    const currentPage = pageForLocation();
    crumb.innerHTML = `${currentPage[1]} <span>/</span> <b>${currentPage[0]}</b>`;
    h1.textContent = currentPage[0];
    description.textContent = currentPage[2];
    document.body.classList.toggle('studio-pick-sort', current === 'h2r' && location.hash === '#pick-sort');
    for (const link of nav.querySelectorAll('a')) {
      const url = new URL(link.href);
      const hash = url.hash ? url.hash.slice(1) : '';
      if (isActive(url.pathname.split('/').pop().replace(/\.html$/, ''), hash)) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
  }
  const foot = document.createElement('div'); foot.className = 'studio-sidebar-foot'; foot.textContent = 'Live views and learning evidence share one workspace. Sensor and robot controls remain owned by their existing pages.'; sidebar.append(foot);

  const work = document.createElement('div'); work.id = 'studio-work';
  const topbar = document.createElement('div'); topbar.className = 'studio-topbar';
  const menu = document.createElement('button'); menu.className = 'studio-menu'; menu.type = 'button'; menu.textContent = '☰'; menu.setAttribute('aria-label','Open navigation'); menu.setAttribute('aria-expanded','false');
  const crumb = document.createElement('div'); crumb.className = 'studio-crumb'; crumb.innerHTML = `${page[1]} <span>/</span> <b>${page[0]}</b>`; topbar.append(menu, crumb);
  const head = document.createElement('header'); head.className = 'studio-page-head';
  const title = main.querySelector('h1');
  const h1 = document.createElement('h1'); h1.textContent = page[0] || title?.textContent.trim(); head.append(h1);
  const description = document.createElement('p'); description.textContent = page[2]; head.append(description);
  if (title) title.remove();
  const content = document.createElement('div'); content.className = 'studio-content';
  main.parentNode.insertBefore(shell, main); content.append(main); work.append(topbar, head, content); shell.append(sidebar, work);
  const overlay = document.createElement('div'); overlay.className = 'studio-overlay'; overlay.addEventListener('click', closeNav); document.body.append(overlay);
  function closeNav(){document.body.classList.remove('studio-nav-open');menu.setAttribute('aria-expanded','false');menu.setAttribute('aria-label','Open navigation')}
  menu.addEventListener('click',()=>{const open=document.body.classList.toggle('studio-nav-open');menu.setAttribute('aria-expanded',String(open));menu.setAttribute('aria-label',open?'Close navigation':'Open navigation')});
  nav.addEventListener('click',(event)=>{
    const link = event.target.closest('a');
    if (!link || !nav.contains(link)) return;
    event.preventDefault();
    closeNav();
    if (link.href !== location.href) location.assign(link.href);
  });
  document.body.classList.toggle('studio-pick-sort', current === 'h2r' && location.hash === '#pick-sort');
  window.addEventListener('hashchange', updateActive);
})();
