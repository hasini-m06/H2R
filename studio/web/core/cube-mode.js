// One optional task setting shared by the perception, recording and display stages.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const VERIFIED = Object.freeze(['red', 'blue', 'yellow']);
  const FOURTH = 'lime';
  const IDS = Object.freeze({ red: 'cube-01', blue: 'cube-02', yellow: 'cube-03', lime: 'cube-04' });
  const STORAGE_KEY = 'code-red.include-fourth-cube';
  let includeFourthCube = false;
  try { includeFourthCube = globalThis.localStorage?.getItem(STORAGE_KEY) === 'true'; } catch {}
  const config = {
    get includeFourthCube() { return includeFourthCube; },
    set(enabled) {
      includeFourthCube = enabled === true;
      try { globalThis.localStorage?.setItem(STORAGE_KEY, String(includeFourthCube)); } catch {}
      return this.snapshot();
    },
    colors() { return includeFourthCube ? [...VERIFIED, FOURTH] : [...VERIFIED]; },
    verifiedColors() { return [...VERIFIED]; },
    idFor(color) { return IDS[color] || null; },
    tintFor(color) { return ({ red: '#ff6b5e', blue: '#5f9dff', yellow: '#f2cf5b', lime: '#b8f56c' })[color] || '#899690'; },
    targetFor(color, targets = {}) { return VERIFIED.includes(color) ? (targets[color] ?? null) : null; },
    status(color, targets = {}) {
      if (color === FOURTH && includeFourthCube) return targets[color] ? 'Target Verified' : 'Detected — Target Unverified';
      return VERIFIED.includes(color) && targets[color] ? 'Target Verified' : 'Target Unavailable';
    },
    snapshot() { return { include_fourth_cube: includeFourthCube, detected_colors: this.colors(), verified_sort_colors: [...VERIFIED], unverified_target_colors: includeFourthCube ? [FOURTH] : [] }; },
  };
  CR.cubeMode = config;
  if (typeof module !== 'undefined') module.exports = CR;
})();
