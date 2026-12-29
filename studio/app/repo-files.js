// Read-only access to result files and selected training evidence. An allowlist, not the repo root:
// data/raw holds recordings of people and must never be reachable from a page. The clip previews may show
// people too: they are served from this machine only and never committed.
const fs = require('node:fs');
const path = require('node:path');

const ALLOWED = [
  /^data\/so101\/eval_results\.jsonl$/,
  /^data\/so101\/loop\/(rounds\.csv|loop\.log)$/,
  /^data\/so101\/loop\/eval(\/[\w.-]+\/videos(\/[\w.-]+\.mp4)?)?$/,
  /^data\/g1\/pipeline\.log$/,
  /^data\/g1\/run1\/eval(\/(control|human)(\/front_[\w.-]+\.json|\/videos(\/[\w.-]+\.mp4)?)?)?$/,
  /^results\/dashboard(\/(top_30\.json|summary\.json|README\.md))?$/,
  /^docs\/JOURNEY\.md$/,
  /^data\/runs(\/[\w.-]+\.(json|mp4|png))?$/, // flat: run records and their media
  /^data\/processed\/video_task\/previews\/[\w.-]+\.png$/,
  /^framework\/tasks\/cube_sort_knowledge\.json$/,
  /^docs\/evidence\/README\.md$/,
  /^docs\/evidence\/g1_humanoid\/training$/,
  /^docs\/evidence\/g1_humanoid\/training\/gr00t_vram_trials(?:\/[\w.-]+\.log)?$/,
  /^docs\/evidence\/g1_humanoid\/training\/vram_and_loss\.png$/,
  /^docs\/evidence\/g1_humanoid\/eval(?:\/(?:open_loop_eval\.log|inference_server\.log|open_loop_eval_traj0_ckpt40\.jpeg))?$/,
];
const allowed = (root, file) => ALLOWED.some((re) => re.test(path.relative(root, file).split(path.sep).join('/')));

// -> { file } | { dir: [names] } | { status: 403 | 404 }
function resolveRepo(repo, rel) {
  const file = path.resolve(repo, './' + rel);
  if (!allowed(repo, file)) return { status: 403 };
  try {
    const real = fs.realpathSync(file); // a symlink must not lead out of the allowlist
    if (!allowed(fs.realpathSync(repo), real)) return { status: 403 };
    return fs.statSync(real).isDirectory() ? { dir: fs.readdirSync(real).sort() } : { file: real };
  } catch {
    return { status: 404 };
  }
}

module.exports = { resolveRepo };
