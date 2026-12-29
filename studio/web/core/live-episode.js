// A finished live run (core/live3d.js) -> the same task, gates and episode shapes the rest of the pipeline uses.
// The object's motion is what is kept (where each cube started, which zone it went to, in what order and when); the
// hand is only a witness, and a run is refused with its reasons before the robot moves. The robot's own motion is the
// Studio's scripted mock policy, not a copy of the hand.
// Axes, slots and clamping follow framework/perception/video_task.py (table_frame, to_seed), so a layout from an
// ordinary camera and one from the iPhone's LiDAR can be used interchangeably.
(function () {
  const CR = (globalThis.CR = globalThis.CR || {});
  const COLORS = ['red', 'blue', 'yellow']; // the 3-cube core task; lime is left out
  const CUBE_X = 0.18, CUBE_Z = [0.19, 0.26], CUBE_GAP = 0.09; // reach-tested box, as in to_seed
  const MIN_STEP_S = 0.3;       // two placements closer than this have no clear order
  const MIN_AXIS = 0.05;        // m between the cubes' and the zones' middles, or "forward" is undefined
  const AMBIGUOUS_BINS = 0.04;  // m sideways between two zones: their left/right order means little
  const MIN_VIEW_DEG = 15;      // looking along the table, a one-pixel error is many centimetres
  // Corner misfit as a share of the longer image side. With +-2 px click errors, runs with a sound layout stayed under
  // 0.008 and the bad ones that fitted poorly were over 0.016 (9 of the team's clips, 10 draws each).
  const MAX_CORNER_PX = 0.012;
  // A carried cube lost to view over its own, same-coloured zone: accepted, but listed in quality.placed_unseen.
  const sank = (e) => e.type === 'place' && e.basis === 'vanished at its zone';
  const r4 = (v) => +v.toFixed(4), r2 = (v) => +v.toFixed(2);
  const mean = (ps, k) => ps.reduce((a, p) => a + p[k], 0) / ps.length;

  // How far the camera looks down at the table's middle, and how badly the clicked corners fit the final calibration.
  function viewQuality(cal) {
    const down = Math.asin(Math.min(1, Math.abs(cal.n[0] * cal.t[0] + cal.n[1] * cal.t[1] + cal.n[2] * cal.t[2]) / Math.hypot(...cal.t))) * (180 / Math.PI);
    const still = { ...cal, intr: { ...cal.intr, cx: cal.w / 2, cy: cal.h / 2 } }; // without the camera drift followed since
    const misfit = Math.max(...cal.facts.plane.map(([x, z], i) => { const p = CR.lift3d.projectPoint(still, x, z, 0); return Math.hypot(p[0] - cal.facts.corners[i][0], p[1] - cal.facts.corners[i][1]); }));
    return { view_down_deg: +down.toFixed(1), corner_misfit_px: r2(misfit) };
  }

  // run: { name, tracker, cameraMoved, times (s, every processed frame) } -> { task, reasons, details }.
  function toTask({ tracker, cameraMoved, includeFourthCube = false }) {
    const R = CR.h2r.REASON, { zones, events, cubes, cal } = tracker, reasons = new Set(), details = [], moves = {};
    const refuse = (code, why) => { reasons.add(code); details.push(`${code}: ${why}`); };
    const quality = { ...viewQuality(cal), placed_unseen: COLORS.filter((c) => events.filter((e) => e.color === c && e.type === 'place').some(sank)),
      detected_unverified_targets: includeFourthCube && cubes.lime ? ['lime'] : [] };
    if (cameraMoved) refuse(R.LOW_CONFIDENCE, 'the camera moved');
    if (quality.view_down_deg < MIN_VIEW_DEG) refuse(R.LOW_CONFIDENCE, `the camera is almost level with the table (${quality.view_down_deg}° down, needs ${MIN_VIEW_DEG}°)`);
    if (quality.corner_misfit_px > MAX_CORNER_PX * Math.max(cal.w, cal.h)) refuse(R.LOW_CONFIDENCE, `the clicked corners do not fit (${quality.corner_misfit_px} px off)`);
    for (const c of COLORS) {
      const mine = events.filter((e) => e.color === c), place = mine.filter((e) => e.type === 'place').at(-1);
      const pick = place && mine.filter((e) => e.type === 'grasp' && e.t <= place.t).at(-1);
      if (!zones[c]) refuse(R.LOW_CONFIDENCE, `no ${c} zone was found`);
      if (!cubes[c]) refuse(R.LOW_CONFIDENCE, `no ${c} cube was found`);
      else if (cubes[c].state !== 'placed') refuse(R.DROP, `the ${c} cube is not on the ${c} zone at the end`);
      else if (!pick) refuse(R.LOW_CONFIDENCE, `the ${c} cube was never seen being picked up`);
      else if (mine.some((e) => e.type === 'grasp' && e.t > mine.find((p) => p.type === 'place').t)) refuse(R.DROP, `the ${c} cube was picked up again after it was placed, so where it started is unclear`);
      else if (mine.some((e) => e.inferred && !sank(e))) refuse(R.OCCLUSION, `moving the ${c} cube was not seen, only worked out`); // any guess makes later starts doubtful too
      if (zones[c] && pick && place) moves[c] = { start: { x: pick.x, z: pick.z }, zone: zones[c], pick: pick.t, place: place.t };
    }
    if (COLORS.some((c) => !moves[c])) return { task: null, reasons: [...reasons], details, quality };

    const order = COLORS.slice().sort((a, b) => moves[a].place - moves[b].place);
    if (order.some((c, i) => i && moves[c].place - moves[order[i - 1]].place < MIN_STEP_S)) refuse(R.LOW_CONFIDENCE, `two cubes were placed within ${MIN_STEP_S} s, so their order is unclear`);
    const list = COLORS.map((c) => moves[c]), a = { x: mean(list.map((m) => m.start), 'x'), z: mean(list.map((m) => m.start), 'z') }, b = { x: mean(list.map((m) => m.zone), 'x'), z: mean(list.map((m) => m.zone), 'z') };
    const len = Math.hypot(b.x - a.x, b.z - a.z);
    if (len < MIN_AXIS) {
      refuse(R.LOW_CONFIDENCE, 'cubes and zones are not separated, so it is unclear which way is forward');
      return { task: null, reasons: [...reasons], details, quality };
    }
    // forward = cubes -> zones; x = up x forward = the demonstrator's left (live x is image-right, z toward the camera)
    const f = { x: (b.x - a.x) / len, z: (b.z - a.z) / len }, origin = { x: (a.x + b.x) / 2, z: (a.z + b.z) / 2 };
    const table = (p) => { const dx = p.x - origin.x, dz = p.z - origin.z; return [r4(f.z * dx - f.x * dz), r4(f.x * dx + f.z * dz)]; };
    const each = (key) => Object.fromEntries(COLORS.map((c) => [c, table(moves[c][key])]));
    const task = {
      frame: "table: metres, x = demonstrator's left, z = forward (cubes -> papers)", cubes: each('start'), targets: each('zone'), pick_order: order,
      events: order.map((c) => ({ colour: c, t_pick_s: r2(moves[c].pick), t_place_s: r2(moves[c].place) })), quality,
      transform: { from: 'live frame: origin = clicked rectangle centre, x image-right, z toward the camera', origin: { x: r4(origin.x), z: r4(origin.z) }, forward: { x: r4(f.x), z: r4(f.z) } },
      detected_unverified_targets: includeFourthCube && cubes.lime ? ['lime'] : [],
      left_out: zones.lime || cubes.lime ? ['lime'] : [],
    };
    return { task, reasons: [...reasons], details, quality };
  }

  // to_seed(): the bins are fixed slots, so the run decides which colour sits in which slot; the cubes keep their
  // relative layout, squeezed into the box the robot can reach. `changed` says by how much.
  function toLayout(task) {
    const left = COLORS.slice().sort((a, b) => task.targets[a][0] - task.targets[b][0]), order = COLORS.slice().sort((a, b) => task.cubes[a][0] - task.cubes[b][0]);
    const mid = [0, 1].map((k) => mean(Object.values(task.cubes), k)), wanted = order.map((c) => task.cubes[c][0] - mid[0]);
    const scale = Math.min(1, CUBE_X / Math.max(1e-9, ...wanted.map(Math.abs))), xs = wanted.map((x) => x * scale);
    for (const i of [1, 2]) xs[i] = Math.max(xs[i], xs[i - 1] + CUBE_GAP);
    const over = Math.max(0, xs[2] - CUBE_X), z0 = (CUBE_Z[0] + CUBE_Z[1]) / 2;
    const cubes = order.map((c, i) => [c, r4(xs[i] - over), r4(Math.min(CUBE_Z[1], Math.max(CUBE_Z[0], z0 + task.cubes[c][1] - mid[1])))]);
    const tx = left.map((c) => task.targets[c][0]);
    return {
      cubes, bins: left.map((c, i) => [c, CR.world.BIN.xs[i], CR.world.BIN.z]), pick_order: task.pick_order,
      bins_order_ambiguous: Math.min(tx[1] - tx[0], tx[2] - tx[1]) < AMBIGUOUS_BINS,
      changed: { x_scale: r4(scale), moved_m: Object.fromEntries(cubes.map(([c, x, z], i) => [c, [r4(x - wanted[i]), r4(z - (z0 + task.cubes[c][1] - mid[1]))]])) },
    };
  }

  // synthetic: the state and action rows come from the simulator; only the layout, order and times come from real video.
  // -> an episode as h2r.buildEpisode makes it, plus `task` and `layout`. run also has rect and sizes (m), for the lineage.
  function build(run) {
    const { task, reasons, details, quality } = toTask({ ...run, includeFourthCube: run.includeFourthCube === true }), { cal, events } = run.tracker;
    const gates = { perception: { pass: reasons.length === 0, reasons, details, ...quality } };
    const base = { clip_id: run.name, source: 'live_video', synthetic: true, source_video: 'real', robot_motion: ROBOT_MOTION,
      configuration: { include_fourth_cube: run.includeFourthCube === true, detected_colors: run.includeFourthCube ? [...COLORS, 'lime'] : [...COLORS], verified_sort_colors: [...COLORS] } };
    const calibration = { focal_px: r2(cal.intr.f), focal_source: cal.focalSource, rectangle_m: run.rect, sizes_m: run.sizes, ...quality };
    const lineage = { clip_id: run.name, timestamps: run.times.length ? [run.times[0], run.times.at(-1)] : [], calibration, events: events.slice(), transform: task && task.transform };
    const unverified = run.includeFourthCube && run.tracker.cubes.lime ? {
      lime: { id: 'cube-04', color: 'lime', target: null, status: 'Detected — Target Unverified',
        position: run.tracker.cubes.lime.pos, frame: 'calibrated_table_rgb_estimate', timestamps: run.tracker.cubes.lime.track.filter(Boolean).map((p) => p.t),
        trajectory: run.tracker.cubes.lime.track.filter(Boolean).map((p) => ({ timestamp: p.t, position: { x: p.x, y: p.h, z: p.z }, source: p.source || 'RGB estimate', uncertainty_m: p.sd ?? null })) },
    } : {};
    if (reasons.length) return { ...base, accepted: false, reasons, gates, task, lineage, unverified_objects: unverified };
    const layout = toLayout(task), W = CR.world, half = W.CUBE / 2, bins = layout.bins.map(([c]) => c), frameAt = (t) => run.times.findIndex((x) => x >= t - 1e-3);
    const targets = task.pick_order.map((color, i) => {
      const [, x, z] = layout.cubes.find(([c]) => c === color), e = task.events[i];
      return { color, pick: { x, y: W.TABLE.top + half, z }, place: { x: W.BIN.xs[bins.indexOf(color)], y: W.TABLE.top + W.BIN.floor + half, z: W.BIN.z }, graspFrame: frameAt(e.t_pick_s), releaseFrame: frameAt(e.t_place_s), tGrasp: e.t_pick_s, tRelease: e.t_place_s };
    });
    lineage.source_frames = [Math.min(...targets.map((t) => t.graspFrame)), targets.at(-1).releaseFrame];
    return { ...CR.h2r.finishEpisode({ ...base, task, layout }, gates, targets, { seed: 0, bins, timestamps: run.times, lineage, includeFourthCube: run.includeFourthCube === true }), order: task.pick_order, unverified_objects: unverified };
  }
  const ROBOT_MOTION = 'scripted mock policy in the Studio simulator; not copied from the hand, not GR00T, not Isaac Sim';

  CR.liveEpisode = { COLORS, ROBOT_MOTION, toTask, toLayout, build };
  if (typeof module !== 'undefined') module.exports = CR;
})();
