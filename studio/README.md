# CODE RED — H2R-SORT Simulation

**Run it as a desktop app:** double-click `Start-CodeRed.bat` (it installs dependencies on first run), or run `npm install` once and then `npm start`. The window opens on the simulator. A bar on every page numbers the demo flow, with a **Next** link: **1 Video** (`pipeline.html`) → **2 2D to 3D** (`mocap.html`) → **3 Robot** (`simulation.html`) → **4 Results** → **5 Proof**; the View menu has the same pages (Ctrl+1 to Ctrl+5), then the others (Ctrl+6 to Ctrl+9). The app (Electron, `app/main.js`) serves the project over a private `app://` scheme (pages live in `web/`) and uses the bundled Three.js in `node_modules`, so it runs offline. Double-clicking the HTML files no longer works, because browsers block module imports from `file://`.

The simulator runs a seeded table-top simulation in which a Unitree G1 humanoid (29 DoF + 5-finger Inspire hands, rendered from Unitree's own URDF and meshes) sorts red, blue and yellow cubes into matching bins. A **mock GR00T-N1.6-like policy** drives it. Success rates are computed from simulated state.

- `index.html` is the earlier scripted UI demo. Its motion is animated and its "86%" is hardcoded. Use `simulation.html` for any numbers.
- `recordings.html` is the standalone WebM/JSON recorder from the earlier package.

**The pipeline view is the PS-02 style human-video → robot pipeline.** It follows the team deck (`H2R_SORT_CodeRed_Template_BlockDiagram_Spaced.pptx`). Details are in the section below.

## Results (`results.html`)

**View → Results** (Ctrl+4) starts with a scoreboard from the run records in `data/runs` (model, scripted and assisted runs, tasks, policies and checkpoints are never added together; fake and sample records are listed but not counted) and each run's per-cube failure labels. It also shows SO-101 and G1 scores by split (learned and assisted counted separately), training status, evaluation videos, the cube-sort task knowledge and the failures from `docs/JOURNEY.md`. It reads the files in the checkout the app runs from; anything absent shows "not run yet". The app serves only the files listed in `app/repo-files.js` (run records and their media, clip previews, the result files), never `data/raw`. In a plain browser, serve the repository root (`python3 -m http.server --bind 127.0.0.1` there, then open `/studio/web/results.html`); that server, unlike the app, exposes everything in the folder, so keep it local.

## Proof (`proof.html`)

**View → Proof** (Ctrl+5) takes one record from `data/runs` and shows the robot's camera frame, video, git commit, arguments, and the human clip its **layout** (not its motion) came from. A model ID and "ASSIST OFF" appear only for a real Isaac run of the fine-tuned model with a recorded checkpoint hash; otherwise the page says why not. Clip previews are read from `data/processed/video_task/previews` on this machine and are never committed.

## Human-video pipeline (`pipeline.html`)

The organisers' Track 4 / PS-02 pages ([codered26.xyz](https://www.codered26.xyz/tracks/track-4/problems/ps-2)) link **no demo video and no dataset**. The brief asks teams to record their own 30–60 demos across 10 or more layouts. Until those exist, `web/core/human-demo.js` renders **30 synthetic human demo clips** (10 layouts × 3 takes, 10 fps, 320×240) with ground truth. "SYNTHETIC" is marked on every frame and in every export. You can also upload your own clip.

| Stage | What runs |
|---|---|
| 01 capture | Synthetic clip, or an uploaded video (decoded in the browser at 10 fps; never uploaded anywhere). |
| 02 calibrate | Four magenta fiducials at known metric positions give a homography. The camera pose comes from it plus intrinsics. One larger anchor marker fixes identity, and handedness fixes direction. For real video without markers, click 4 points instead. |
| 03 2D→3D | Colour-blob detection lifts cubes and the hand onto metric table planes. Scale comes from the fiducials. Height is **not observable** from one camera: resting cubes use their known centre height, and carried cubes use a 0.15 m prior. Segmentation is cube-first: a pick is a displacement over 8 cm, and its timing is walked back from there. Bin colours are read from pixels. |
| 04 retarget | Object-relative pick/place targets go to IK, with a residual check. Wrist motion is never copied into joints (the brief forbids it). |
| 05 gates | Perception (fiducial reprojection ≤ 3 px, rest-window coverage ≥ 0.8, hand present at the grasp), drop/wrong bin, IK residual, physics replay in the sim, and integrity (monotonic timestamps, finite values, shapes). Reason codes: `LOW_CONFIDENCE OCCLUSION IK_FAIL DROP OBJECT_DRIFT INVALID_SCHEMA`. `COLLISION` can't fire, because the replay stops the arm at a contact instead of rejecting it; the robot has no per-link collision model (cubes and the hand's palm box do; see Physics). |
| 06 package | In the view: LeRobot-v2-*style* JSON: `meta.info`, `tasks`, `modality`, a `rejected` list, and per-episode lineage (clip, frames, calibration) plus 20 Hz rows (`observation.state` 8-D, `action` 43-D). On disk, the real GR00T (parquet) and Isaac Lab (HDF5) formats come from the dataset export below. |
| 07 mock post-train | Gradient descent on NLL fits a softmax next-cube model: `-w·distance(previous bin, cube) + b[colour]`. It's trained three times on matched data: human-derived, scripted control, and shuffled-clip negative control. |
| 08 evaluate | 30 held-out seeds (9000–9029, disjoint from demo layouts 5000–5009). Reports cubes /90, full successes /30, drops, retries, time, falls (N/A, fixed base), and paired 95% CIs in percentage points. |
| 09 execute | The fake GR00T (base or adapted) runs a held-out seed in 3D. |

Measured results (nominal noise):
- **2D→3D:** the 24 clean clips recover rest poses within 1.5 mm; the demonstrated order is recovered in 30/30 clips, defect clips included.
- **Gates:** all 6 injected defects are rejected (camera bump → `LOW_CONFIDENCE`, occluder → `OCCLUSION`, fumbled drop → `DROP`), and all clean clips are accepted.
- **Training:**
  - Human data learns nearest-first (w ≈ 42/m) and changes the pick order on 47% of held-out seeds.
  - The scripted control reproduces the planner exactly.
  - The shuffled control learns nothing (NLL only falls from 0.90 to 0.83).
- **Human − scripted:** 0 pp success (both at ceiling), +0.03 s [−0.15, 0.21] time. That's a null result. With a mock policy it shows the harness works, not that the method works.

**Not a PS-02 submission.** PS-02 scores real Isaac Sim rollouts and a real GR00T N1.5/N1.6 checkpoint with training logs. This prototype shows the pipeline, gates, data contract and evaluation design.

## Live 2D → 3D (webcam or your recording)

In the pipeline view, press **Live camera** or choose a recording. Enter the size of something flat and rectangular on the table (an A4 sheet by default, or one paper zone, 10.5 × 10.5 cm) and click its four corners: far-left, far-right, near-right, near-left. The page then shows cubes, target zones and hands in metres in the 3D view, with a list of grasps and placements. **Save run** writes zones, events and carried paths as JSON. The code is `web/core/live3d.js`; a recording with the four magenta markers still goes through the offline pipeline above.

iPhone spatial recordings (`.zip` with an `.mcap`) are converted first: `python tools/live3d_eval/prepare.py CLIP.zip OUT_DIR`.

| Step | Method |
|---|---|
| Table and camera | Homography from the four corners, then damped least squares over camera pose, focal length and zone size. Clicks, a typical focal length (0.8 × the longer image side) and the zones being equal squares are each weighed by how far they can be trusted. The plane constraints on the focal length are Zhang's (2000) |
| Cube or zone | Pixel area compared with what a 5 cm cube or a 10.5 cm zone would cover at that spot (sizes can be changed) |
| Carried height | The outline of a cube of known size is fitted to the visible pixels, treating fingers and a same-coloured zone as unknown, then smoothed by a Kalman filter that trusts sharp fits more |
| Hidden cubes | Drawn faint. One in the hand moves with the fingers; over its own zone, where paper and cube share a colour, it sinks onto the zone; otherwise it keeps its last place. A move that was not seen is marked *inferred* with its reason, and a cube that vanished while being put on its own zone is marked *hidden as it landed*; if a hidden resting cube turns up where it was, the guess is withdrawn |
| Camera movement | A small shift of all zones together is followed; a large one stops tracking until the corners are clicked again |

**Check and repeat on the robot** turns a finished run into the pipeline's task: where each red, blue and yellow cube started, which zone it went to, in what order and when. It is refused, with reasons, if a pick was not seen, a cube is not on its zone or was picked up again after it was placed, the camera moved or is almost level, or the corners do not fit. If accepted, the simulated G1 repeats the layout and order in panel 09 with its own **scripted** motion, not a copy of the hand. Cubes are moved to fit the robot's reach, and the page says by how much. **Export checked runs** saves accepted and refused runs as JSON; the rows are simulated and marked `synthetic`. It is not GR00T parquet and not an Isaac result. Of 17 real clips, 10 were accepted: 9 of the 10 are overhead views.

**Accuracy** (`tools/live3d_eval/eval.js`, RGB only, on the team's iPhone clips; the truth files are made by `prepare.py --truth`). *Layout* compares cube-to-zone and zone-to-zone distances with `framework/perception/video_task.py`, which uses the phone's LiDAR and tracked pose. Nobody clicked these corners: the script projects a rectangle from the LiDAR table plane and adds up to ±2 px of random error at 320 px, 20 times per clip, so "140/140" is 7 clips × 20.

| View | Clips | Layout error, A4 sheet: median (90th percentile) | ... one zone instead | Placement order right, A4 / zone |
|---|---|---|---|---|
| Overhead | 7 | 0.2–1.8 cm (0.6–3.4) | 0.4–1.9 cm (0.8–3.8) | 140/140, 140/140 |
| Slanted (`Front_File_001`) | 1 | 0.4 cm (2.6) | 0.6 cm (2.6) | 19/20, 18/20 |
| Nearly level with the table (`Front_File_003`) | 1 | 3.1 cm (18.9) | 2.0 cm (12.7) | 9/20, 15/20 |

| While carried or tracked | Overhead, 9 clips: medians (90th percentiles) | `Front_File_000` |
|---|---|---|
| Cube, visible | 2.6–6.7 cm (5.7–14.8) | 14.4 cm (19.7) |
| Cube, hidden, position guessed | 4.4–8.7 cm (7.2–28.6) | 6.1 cm (6.9), 7 frames |
| Always assuming 15 cm height | 3.8–10.2 cm; better than this method in 4 of 9 | 23.8 cm (28.2) |
| Knuckles | 4.2–13.4 cm (14.5–39.5) | 13.1 cm (22.6) |

So the layout and order are reliable from overhead; the height of a carried cube is a rough estimate. The LiDAR itself reads cubes that lie on the table 0.9–3.6 cm off, and is unusable for this in six other front and side clips, which are not scored. In rendered scenes with exact truth and fingers over the cube, the median error is about 2.5 cm (4–6 cm with 40% of the cube covered). These clips were also used while building the method, so new recordings may do worse; there is no valid held-out figure.

Limits: red, blue, yellow and lime objects only, one of each; the camera must stay fixed. Large camera moves stop tracking once zones have been found, but one clip in which the phone moved 71 cm was not flagged (nothing was logged either). Checked in the app with clips fed in as a fake webcam (20–30 fps), not with a physical webcam.

## Robot model (Unitree G1)

GR00T N1.6 is a policy, not a robot. NVIDIA's N1.6 release shows it on the **Unitree G1** (its research page has G1 loco-manipulation demos, and its Isaac Lab-Arena G1 pick-and-place task uses N1.6), so that's the body shown here, with the 5-finger Inspire hands. The G1 is built from Unitree's published description: `g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf` (saved as `web/assets/g1/g1_inspire.urdf`) and its STL meshes, from `unitreerobotics/unitree_ros` at the commit in `web/assets/g1/SOURCE_COMMIT`, under BSD-3-Clause (full licence in `web/assets/g1/LICENSE`).

- **Meshes:** `node tools/pack-g1.js` packs them into `web/assets/g1/g1-model.js` (vertex clustering at 1 mm, 0.5 mm for the hands: 344k triangles, 4.1 MB) as a plain script. The logo mesh is left out.
- **Kinematics:** `web/core/g1.js` runs URDF forward kinematics, a 7-DoF arm IK with a fingers-forward-down preference and a natural-posture preference, and Inspire finger closing (6 actuated joints per hand; the distal joints follow the URDF mimic couplings). The rendered hand tracks the sim's grasp point within 4 mm. The 43-D action layout keeps 7 hand slots per side.
- **World scale:** the table, bins and spawn area are scaled to the G1's real reach (shoulder at 1.06 m, about 0.45 m to the grasp point). The robot faces +z, so its left arm is at +x.
- **What moves:** the legs and waist hold a fixed standing stance (fixed base). Only the arms and hands move. There is no balance. The arms are kept off the torso and each other by the IK, not by contact forces.
- **Rest pose:** an idle arm rests with its upper arm down and its hand by the waist, in front of the table edge (0.81 m), rather than held up in front of the chest.
- **Look:** crease-aware normals (seams sharper than 30° stay hard), image-based studio lighting with ACES tone mapping, and the URDF's own two-tone scheme as materials (satin covers, titanium structure, dark waist and wrist housings, rubberised fingers, gloss-black visor).

## Physics

`web/core/physics.js` is a small rigid-body engine for the cubes, written for this project with no dependency. Each cube has position, velocity, orientation and spin under gravity. Sequential-impulse contacts with Coulomb friction (μ 0.5) and restitution (0.3) act against the floor, the table, every bin floor and wall, and the other cubes. It runs 8 substeps per 60 Hz step and is deterministic, so a seed replays exactly. `web/core/physics-grasp.js` adds the robot-hand side.

- **Free cubes** fall, bounce, tumble, slide and stack. A cube that hits a bin rim can bounce out or land in the next bin; only a cube resting inside its own bin counts.
- **Arm joints** (`robot.js`) are a PD servo with limits, not constant-velocity motion: critically damped (ω 120 rad/s), acceleration capped at 100 rad/s², speed at 2.2 rad/s, semi-implicit integration at 240 Hz. A step command ramps velocity up and down with no overshoot (test bound: under 2%). The gripper has its own servo (ω 100, 120/s², 5/s). The planners in `fake-groot.js` and `teach.js` roll out the same `servoArm`, so their model matches the plant. The runner blends each 20 Hz action waypoint linearly over its three sim steps.
- **Grasp** is compliant and friction-limited, not a weld. A held cube is a dynamic body pulled to the grasp point by a critically damped spring (ω 70 rad/s), with its orientation held by an angular spring toward the one it had at grasp. The spring force is capped at μ·grip force (0.9 × 2.5 N × finger closure, about 28 m/s² of cube acceleration). Gravity acts, so the weight shows as a ~2 mm sag; in steady transport the cube lags the grasp point by under 2 mm. A hard enough acceleration (for example a step command 12 cm upward) pulls the cube out of the fingers: the runner logs a `slip`, the cube falls under physics, and the policy re-grasps it. `bumpGrasp` breaks the grip with an impulse and logs a `bump`. A cube held by the user (drag) stays kinematic.
- **Solid arms** (`web/core/hand-physics.js`): the pose that is drawn is the pose that collides. Each forearm, palm and finger is a chain of spheres fitted to its G1 mesh at load (fingers within about 3 mm, palm and forearm within about 16 mm). The table and bins stop an arm: its grasp point is pushed back out and the joints follow. A free cube is pushed; one that cannot move stops the arm. In the solver the table has the last word, so a hand cannot press a cube through it.
- **Fingers:** each finger stops where it touches a cube or the table and folds away from a bin. Fingers keep out of the whole bin, opening included. A closing finger gives way on contact: only the hand's own motion pushes a cube.
- **Finger motion:** each finger speeds up and brakes (at most 3 closures/s, 40 closures/s²), follows the index by a little (pinky and thumb last), and rests on what it touches: "back off" and "come closer" have different thresholds, so it does not tremble. A full grip takes about half a second. An idle hand hangs slightly curled, and a copied hand eases in and out.
- **Reaching near a bin:** open fingers are longer than the gap between a front-row cube and the bin, or land on a cube close behind the one to pick, so the policies and grab assist part-close the hand first (`openGrip`), and the policies come in from above and outside (`reachGoal`).
- **What counts as a grip:** the cube is within `graspTol` of the grasp point and either centred (under 16 mm sideways, 8 mm vertically, `ALIGN` in `runner.js`) or touched by two fingers and the thumb or palm. Otherwise a `miss` is logged, with the offsets.
- **Hand choice and grasp shape:** the hand nearer the cube does the pick (both G1 arms reach every bin), latched once chosen so camera noise near the midline can't swap hands mid-reach. The G1 hand grasps from the side: fingers forward and nearly level, palm rolled partly down, the cube seated at the finger roots so the middle, ring and pinky fingers curl around it and stop on its faces. Over 5 checked episodes no finger point goes below the tabletop (lowest 2.5–8 mm above it).
- **Not modelled:** bins are fixed to the table, a held cube hangs on a spring at the grasp point (the grip force is a single number, not a sum of finger forces), the arms do not feel the load, and the hand's tilt does not turn the cube.

Measured with the same seeds (100 episodes from seed 1847; stress = perception noise, calibration bias and policy residual all 3× default):

| | kinematic, welded grasp | spring grasp, palm box only | solid arms and fingers | slower, eased fingers (now) |
|---|---|---|---|---|
| nominal success | 100% | 100% | 100% | 100% |
| zero noise | 100% | 100% | 100% | 100% |
| degraded ×2 | 97% | 100% | 100% | 100% |
| stress ×3 | 74% | 89% | 99% | 96% |
| taught skill (`evaluateSkill`, nominal) | 100% | 100% | 100% | 100% |
| mean episode time, nominal | 7.37 s | 7.40 s | 7.55 s | 12.1 s |
| 100-episode nominal batch, Node | about 1.5–1.7 s | about 2.6–2.9 s | about 17 s | about 30 s |
| bump 15 steps after the first grasp, 200 seeds | 198/200 | 200/200 | 198/200 | 198/200 |

With solid hands a bad aim shoves the cube, so the policy looks more carefully: it averages a still cube with a running mean, takes the camera's noise from how its own hands scatter, restarts the average for a cube its closed hand has touched, looks again before going down when unsure, and after a miss opens the hand and lifts before moving sideways.

Earlier, for the spring grasp: two perception changes were needed to keep the stress rate up once the grasp needed real alignment (without them stress was 51%). The mock policy now averages a still cube's detections (exponential moving average, restarted when it jumps), and it estimates the camera's extrinsic bias from the robot's own hands: the observation has a `detection.hands` entry (each hand's grasp point seen by the head camera, same noise model and the same bias as the cube detections), and the policy subtracts the mean gap to the hand's known joint-state position. Without this self-calibration, stress success falls to about 51%, so it carries much of the stress result. A grasp needs the cube within 16 mm sideways and 8 mm vertically of the grip point (8 mm is the gap between a cube top and the palm, so a grasped cube never starts inside the palm). `teach.js` also re-picks its target at every imagined step now; before, it could imagine re-grasping a cube it had just released.

## Dataset export (GR00T + Isaac Lab)

This runs the same pipeline on all 30 clips and saves every stage to `data/export/` (gitignored). **View → Dataset export** (Ctrl+8) shows the result. The view replays each clip's human video next to its robot camera, plots raw against processed data and the supervision signal, and shows gate results, file layout and validation.

**In the app:** open View → Dataset export (Ctrl+8) and press **Generate dataset**. It takes about a minute and shows progress, then reloads with the new data. `Start-CodeRed.bat` sets up the Python environment it needs (`tools/groot_export/.venv`) on first run. You can set `CODE_RED_PYTHON` to use another Python that has the packages. The same thing from a terminal:

```
node tools/export-dataset.js                                 # stage 1: pipeline -> data/staging
python tools/groot_export/export.py --overwrite              # stage 2: -> data/export + validation
python -m pytest -q tools/groot_export                       # needs: pip install -r tools/groot_export/requirements.txt
```

| Path | Contents |
|---|---|
| `raw/human_demos/clip_NNN/` | `video.mp4` (the human demo, 10 fps), `ground_truth.parquet` (simulator truth for hand, cubes and phase), `meta.json` (layout, seed, injected defects, `synthetic: true`). |
| `processed/human_demos/clip_NNN/` | `track.parquet` (the 2D→3D hand and cube tracks), `reconstruction.json` (calibration, rest poses, order, bins, targets), `detections.json`. |
| `processed/groot_lerobot/` | LeRobot v2.1 plus `meta/modality.json`, accepted episodes only. 20 Hz parquet: `observation.state` float32[8] and `action` float32[43] (the robot supervision). Video key `observation.images.scene_cam`. `stats.json` is included. Splits: `train` holds layouts 0–7 and `val` holds layouts 8–9, so the held-out layouts don't overlap. `modality.json` declares only the arm and hand action groups, because legs and waist are constant on the fixed base. |
| `processed/isaaclab/dataset.hdf5` | Isaac Lab `HDF5DatasetFileHandler` layout: `format_version=1` (XYZW quaternions), `data/demo_N/{actions, processed_actions, obs/{joint_pos, cube_*_pos}, initial_state, states}`, with `num_samples`, `success`, `seed` and `clip_id` attributes, and `total`/`env_args` on `data`. |
| `validation/` | `gates.json` (every clip's four gates and reason codes). `report.json` (982 checks): a structural diff against NVIDIA's `cube_to_bowl_5` sample (copied in `tools/groot_export/reference/`), lengths, indices and timestamps, video frames per row, recomputed stats, state↔action tracking and joint limits, byte equality between HDF5 and parquet, and confirmation that every injected defect was rejected. |

Limits:
- The robot camera is the pipeline's raster camera with stick arms, not an Isaac Sim render.
- `joint_position` in the HDF5 is the 8-D reduced state, not the G1's full joint list.
- Cube orientation isn't recorded, so it's written as identity.
- No real GR00T loader has been run on the output; the reference diff stands in for one.

## Body mocap (real video → 3D body + hands)

**View → Body mocap** (Ctrl+2) runs two Google MediaPipe models (Apache-2.0) on real video, on the CPU: Pose Landmarker (33 body keypoints, head to feet) and Hand Landmarker (21 keypoints per hand). Sources: 8 downloaded real clips (`web/assets/videos/`: 3 full-body exercise clips, CC BY 3.0, and 5 sign-language/hand clips), any video file you open, or the webcam. It draws the keypoints on the frame and shows a rotatable 3D skeleton: the body in metres around the hips, with each hand attached at the body's wrist. **Export 3D track** saves every frame (body + hands) as JSON. On the squat clip the body was tracked in 100% of frames at ~100 ms per frame (pose + hands together). Distance from the camera isn't measured, and the model guesses limbs that are out of frame. Hands alone were tracked in 78% of frames of the sign-language sample; fast motion, blur and hidden fingers are where it misses. Body keypoints are not yet fed into the robot (the Teach view uses the hand).

## Teach by demonstration (RGB mocap → skill → physics sim)

**View → Teach by demonstration** (Ctrl+6). Start the webcam (or open a video). A virtual table with cubes and bins is drawn over the image. Pinch (thumb to index) over a cube, carry it to the bin of the same colour and open your hand: the cube follows your fingers. **Record** a few demonstrations on different layouts, then **Train**. `web/core/teach.js` segments each demo into grasp/release events (pinch hysteresis), matches them to cubes and bins, and learns a skill: carry speed, the sideways shape of the carry path, the release offset from the bin centre, and your colour order. **Run** executes that skill with the simulated G1 in the physics sim on a new layout; **Evaluate** runs 50 new layouts and compares with the scripted baseline. Demos and the skill can be saved as JSON.

Honest scope: hand tracking is real (MediaPipe). The table mapping is a fixed full-frame mapping, not a calibrated table. Height can't be measured from one camera, so the robot carries at a fixed safe height. The "skill" is a small set of learned parameters, not a neural network. With 3 scripted test demos it sorts 100% of 50 layouts; real webcam demos are untested so far.

## Human arm (move the robot with your own arms)

**Update, 2026-12-24.** *Copy my arms* is now the default mode; *Table control* (one hand used like a mouse) never copied joints. Arm directions are read relative to your torso instead of the camera, and the depth of each arm bone is corrected from how short it looks. On seven clips of two people, the drawn robot's forearm is a median 8–27° from the person's in six clips and 39° in one where the arms mostly hang down; the upper arm 10–20°. With the hips cropped out of the picture (as on a laptop) the forearm is at 14–28° and 35°, against 19–43° before. 90th percentiles are 17–55° (forearm). **Read these as rough:** the truth is the phone's LiDAR sampled at the tracker's own joint pixels, the LiDAR was later found unstable in most of these clips (frames with implausible bone lengths were dropped), the clips were used for tuning, and the measuring script is not in this repository.

Grab assist now takes one cube at a time. With both hands in view it used to pick up two whose bins could be on opposite sides, and the arms blocked each other: over 120 simulated two-hand runs with a 10 cm depth error, 110 → 117 finished and the mean run went from 12.0 to 8.1 s. The rest end with a cube knocked into the wrong bin or off the table; press **New layout**.

**View → Human arm** (Ctrl+7). The robot follows as soon as the webcam is on. At a close laptop camera, where only your head, shoulders and hands are in view, each robot arm is driven by **Hand Landmarker**. Its sideways and vertical position comes from where your hand is relative to your shoulder, scaled by your shoulder width. Forward and back come from how big your hand looks compared with your shoulders. Pose places arms that are cut off at the chest badly, even at high confidence, so Pose arm joints count only when they're inside the picture. **Table control** (**Copy my arms** is the default): one hand moves the robot hand over the table like a mouse. Left and right in the picture move it across the table, and raising your hand reaches farther. Both are measured in shoulder widths, so your distance from the camera doesn't matter. The arm on the side of the hand you raise does the work (the right one if both are up), and the arm holding a cube keeps it. The commanded hand moves at a limited speed and acceleration, gentler while holding a cube, and never asks a joint for more than 90% of its top speed. A test sorts all three cubes in the physics sim from a hand position that's ±2% of the frame off, with no pinch. **Grab assist** (on by default): hold your hand still for a moment near a cube (within 10 cm sideways; depth counts half, because one camera measures it badly) and the robot hand lines up over it, lowers, closes and lifts by itself. An arrow and a white frame mark the cube it will take, then the bin to go to, and a line of text says what it is doing. If the fingers miss, the hand reopens and tries again. A held cube is lifted straight up before it moves sideways, and within 12 cm of its own bin the hand moves over the bin and lets go. With grab assist off, pinch or press Space to grip; in Table control the pinch also lowers the hand onto the table and lifts it again. `test/teleop.test.js` checks that an operator who aims 4 cm off the cube and 6 cm off the bin, and never pinches, sorts the cube with the assist and misses without it. Start the webcam and press **Calibrate**: hold still with both arms in view for 3 seconds (it measures your arm length; any pose works). MediaPipe Pose tracks your shoulders, elbows and wrists, and `web/core/teleop.js` puts the G1's hand where your wrist is relative to your shoulder, scaled by your arm length vs the G1's 0.48 m reach and smoothed, so the robot arm points the way yours does. Your left arm drives the robot's left arm. A pinch (thumb to index, from Hand Landmarker) closes the robot hand. Targets are kept within reach and never below a cube's centre over the table. The robot, grasps and cubes run in the same physics simulation, with one 60 Hz step of control lag. The 3D view is from above the robot's head, looking the way it does, so its body does not hide the cubes and left and right match your mirrored webcam image. An arm is followed only while its shoulder, elbow and wrist are visible to the camera; otherwise, after 1 s, the robot arm relaxes to rest (the page shows "not in view"), unless it is holding a cube, which it keeps in place until you are back, because MediaPipe guesses arms that are out of frame. With a laptop camera at a desk that usually means sitting back so your elbows and hands are in view.

Tested: `test/teleop.test.js` checks the calibration, direction mapping (toward camera = forward, up = up, your left = robot left), clamping, grip hysteresis, and that an operator driving one hand picks the red cube and drops it in its bin in the physics sim. Checked on real footage: MediaPipe Pose run on the four frontal clips in `web/assets/videos/` (sign language and a hand wave), fed frame by frame through this mapping and the robot IK. With calibration done mid-clip, the robot's shoulder→hand direction matches the person's shoulder→wrist direction at cosine 1.00 median and 0.99 worst case. The earlier relative mapping, which tied the calibration pose to a fixed ready pose, scored 0.75 median and −0.01 worst. The whole arm follows too: your upper-arm and forearm directions are passed to the G1's 7-joint arm solve, so its elbow and wrist copy yours while the hand stays on its target. On the same clips the upper-arm direction match went from 0.77 to 0.96 median (worst 5%: 0.34 to 0.78), and the hand error stayed 0 mm. The physics control arm still uses the 3-joint abstraction, so the elbow pose is visual and doesn't change what the robot can grasp. It assumes you face the camera. Not yet tested with a live person on a webcam.

**Update, 2026-12-22.** The cosine figures above were measured before this change. Your upper arm and forearm directions are now each copied onto the G1's own segment lengths, the pose tracker leads whenever your elbow is in view, and the drawn arms have joint speed limits and stay out of the torso. On seven synthetic arm motions (8 mm tracking noise, same script before and after, shared PC), the median upper-arm error went from 26 to 5 degrees and the forearm from 58 to 7, and solving one arm from 14.6 to 1.6 ms. Sweeping an arm sideways in Mimic arms covers 158 degrees without entering the torso (before: 177, with the arm inside the torso in 30% of frames); Table control covers 103 (before: 51). Not measured on real footage or a live person.

**Update, 2026-12-24: easier picking.** `node tools/webcam-operator.js [table|mimic] 100 [normal|rough|real] [watch]` runs a simulated operator (20 fps tracking, 0.15-0.2 s lag, shake, dropouts, aim off by 2.5-4 cm; "real" adds a wandering 10 cm depth error) through the assist and the physics. In mimic mode the noise is added after the arm mapping, so that mapping is not exercised. First version → now, 100 seeds per row, grab assist on:

| mode, operator | cubes sorted of 300 | s per cube | missed grips | slips | wrong cube taken |
|---|---|---|---|---|---|
| Table, normal | 298 → 300 | 2.9 → 3.2 | 2 → 0 | 4 → 0 | 1 → 5 |
| Table, rough | 300 → 300 | 3.9 → 3.4 | 29 → 0 | 2 → 0 | 19 → 18 |
| Copy my arms, normal | 300 → 300 | 3.4 → 3.4 | 24 → 0 | 0 → 0 | 2 → 5 |
| Copy my arms, rough | 294 → 300 | 7.0 → 4.9 | 109 → 0 | 63 → 0 | 12 → 13 |
| Copy my arms, real | – → 300 | – → 5.9 | – → 0 | – → 0 | – → 10 |
| Copy my arms, real, reacts to the marker | – → 300 | – → 5.6 | – → 0 | – → 0 | – → 3 |

**Update, 2026-12-25: slower and calmer.** The hands move at most 0.45 m/s, down from 0.8. 120 seeds per mode, rough operator, before → after: copy my arms 356 → 358 of 360 cubes, 7.4 → 5.7 s per cube; table 358 → 358, 4.3 → 5.5 s per cube.

Fumbling is gone, but the wrong cube is taken about as often as in the first version (34 → 41 over the first four rows). An operator who reacts to the arrow that marks the next cube avoids most of these. These are simulated operators, not people: no live person has tried it on a webcam yet. The physics changed in one place: two cubes lying close together no longer keep each other from coming to rest. The 100-episode results in the Physics section came out the same before and after.

## Desk arm (your arm moves a 4-servo desk kit)

**View → Desk arm** (Ctrl+9). A 3D model of a MeArm-style 4-servo acrylic kit follows your right arm from the webcam, seen from behind so left and right match your mirrored picture. Your shoulder, elbow and hand carry the same colours as the matching parts of the model. MediaPipe Pose and Hand Landmarker track you; `web/core/desk-arm.js` turns where your hand is relative to your shoulder into base, shoulder and elbow angles, and your pinch into the gripper. If you are lost from view, the arm holds its last pose.

- **Train my range** records 8 poses (5 seconds to get ready, 2 to hold) so your own reach fills the arm's reach. A pose that was not seen is repeated. The result is kept on this computer; **Reset my range** removes it.
- **Sliders** move the arm while the webcam is off. They set left/right, height, reach and gripper, not single joints, so every position is one the rods allow.
- **Keyboard**, while the webcam is off: left/right, up/down for reach, W/S for height, Space for the gripper.
- **Cubes and bins.** `web/core/desk-arm-physics.js` moves the model with eased servos at a calm chosen pace (metal arm: 75 degrees/s, far below the datasheet), shows how hard each servo works, and lets the claw pick cubes up and drop them in the bin of the same colour. **Grab assist** takes a cube once you rest near it, and then finishes the pick even if your hand drifts. Servo behaviour, part weights, claw size and friction are estimates from datasheets and photos. The simulation never changes what is sent to the real arm, and assist is off while it is connected.
- **Connect real arm (USB)** sends the same angles to an Arduino Nano with the `arm_nano` firmware (not in this repository) over Web Serial at 115200. It is off until you press it, and it stops if the Nano restarts, loses its servo board or is unplugged. Disconnecting does not relax the arm: it holds its pose until you cut the servo power.

**What is not proven.** Only the simulated model has been exercised. The USB link has been tested against a fake port, never a real arm. Joint limits, rod limits and the shoulder pivot height are placeholders until the real arm is measured, so calibrate before connecting; the first move is at full speed. Wrist tilt and twist are not copied, because the kit has no servos for them. The camera must be level, and depth from a single camera is the least accurate direction.

## Real arm + robot-mounted iPhone

The updated **Real arm** page uses the Code Red Vortex `main` webcam-follow page and its existing direct Web Serial path to the ESP32. The webcam stays the human-motion input. A separate iPhone pane reads the existing H2R RGB MJPEG, depth MJPEG, and status WebSocket; it shows cube overlays, frame-labelled coordinates, confidence, and only available observed-surface dimensions. Phone perception never calls the arm controller. Table XYZ and full cube dimensions remain unavailable unless the sensor data and operator calibration support them.

The `metal-arm` branch contains a different Real arm controller/UI implementation. This integration uses the requested Code Red `main` version as-is and does not merge or modify the `metal-arm` version. The serial path and phone view have software tests only; no physical robot or ruler validation was performed here.

## Real pick-and-place data (not in git)

`data/costar/` holds a 127 MB subset of the JHU CoSTAR Block Stacking Dataset (CC BY 4.0, see `data/costar/ATTRIBUTION.md`): 12 preview videos and 3 full episodes of a real robot picking and placing red, blue, yellow and green blocks, with RGB + depth frames, camera intrinsics, joint angles, gripper state and object poses. It is real robot data, not human video. `data/` is git-ignored because of its size; re-download from the Internet Archive if needed.

## Live interaction

`web/core/interact.js` lets a judge disturb a running episode in the simulator; the policy re-observes and recovers on its own. Disturbances are seeded (episode seed plus a disturbance counter) and logged as `disturbance` events.

- **Bump the grasp:** knocks the held cube out of the hand with a ~0.5 m/s sideways push, a 0.4 m/s pop and some spin. It never knocks the cube backward, because behind the bins is out of the G1's reach. In a 600-run sweep (200 seeds × 3 bump timings) the robot recovered in 598; the other 2 cubes left the table.
- **Throw a sorted cube back:** tosses a cube from its bin onto a free spot of the spawn area. A finished (successful) episode resumes with 15 s more time and logs a `resume` event. A failed episode can't be revived.
- **Drag a cube:** drag any cube the robot is not holding in the 3D view; it is carried above the bin walls and dropped as a free body when you let go (release speed capped at 0.4 m/s). Dropping it after a success reopens the episode. The policy cannot see or grasp a cube while you hold it.
- **Table depth:** the table now extends 19 cm behind the bins (0.84 × 0.54 m). With the old 5 cm, a cube dropped on a bin's back rim toppled off the table (96 of 676 test drops); now 0 of 676 do.

## What is real and what is mock

| Part | Status |
|---|---|
| World | A real (simple) simulation: a seeded 60 Hz loop, gravity on falling cubes, and support from table, bin floor, bin rim and stacked cubes. |
| Robot | A fixed-base upper body with two 3-DOF arms and grippers. It has analytic IK, joint limits and PD servo dynamics with velocity and acceleration limits. |
| Grasping | A cube is gripped only if it is between the closing fingers (16 mm horizontal, 20 mm vertical, 22 mm overall). It is then held by a friction-limited spring and can slip. Otherwise the event is logged as a `miss`. |
| Success | Read from the final state: each cube must be resting inside its own bin, below the rim. |
| Policy | **Mock.** No neural net, no NVIDIA weights. Only a GR00T-style *interface shape* is imitated (not verified against the real Isaac-GR00T configs). |
| Physics engine / Isaac Sim | **Not used.** Cubes have their own small rigid-body solver (see Physics), and the arms and fingers are solid to cubes, table and bins. |

## Mock GR00T (`web/core/fake-groot.js`)

The policy entry point is `policy.get_action(obs)` (alias `getAction`). It returns `action` (16 × 43) plus per-part slices `action.left_arm`, `action.right_hand`, etc. The observation dict uses GR00T-style keys:
- `video.ego_view` holds head-camera detections with Observation2D pixel coordinates and Pose3D positions.
- `state.left_arm`, `state.right_arm`, `state.left_hand` and `state.right_hand` hold joint and gripper state, with `state.*_arm_vel` and `state.*_hand_vel` for their velocities.
- `detection.hands` holds each hand's grasp point as the head camera sees it (noisy and biased like the cubes).
- `annotation.human.task_description` holds the language instruction.

Each call works in two stages:
- **"System 2"**: parses the instruction into an ordered colour plan. Changing the text changes the pick order and which cubes are in scope.
- **"System 1"**: rolls a scripted IK expert forward 16 steps. It then runs 4 flow-matching-style Euler steps from seeded noise toward that reference, plus a small residual error, and returns a **16 × 43 action chunk**.

The sim executes 8 of the 16 actions at 20 Hz, then queries the policy again (receding horizon). Latency is measured, not invented.

43-D action layout (G1-style): legs `0–11`, waist `12–14`, left arm `15–21`, right arm `22–28`, left hand `29–35`, right hand `36–42`. The mock drives shoulder pitch, shoulder yaw, elbow and the hand blocks. Every other DoF is held at home.

## Where failures come from

There are three noise sources, each on its own RNG stream:
- per-query perception noise
- a per-episode camera calibration bias
- policy residual error

The page has presets for these. Measured over 100 episodes from seed 1847:

| preset | task success | grasp misses / ep |
|---|---|---|
| zero | 100% | 0.02 |
| nominal | 100% | 0.07 (recovered by re-grasping) |
| degraded ×2 | 100% | 0.23 |
| stress ×3 | 96% | 1.46 |

## Evidence contract

`Observation2D → Pose3D → SkillEvents → Action43D → EpisodeResult`

**Export JSON manifest** downloads a file with:
- the seed, the noise and tolerance settings, the 43-D layout and the policy disclaimer
- the summary and every episode with its events

Re-running the same seed and settings reproduces it exactly; only wall-clock latency differs.

## Files

```
Start-CodeRed.bat         double-click launcher (installs on first run, then starts the app)
app/main.js               Electron desktop app: window, menu, app:// file server
web/simulation.html       simulator page
web/pipeline.html         human-video → robot pipeline page
web/core/world.js         scene, RNG, success check
web/core/physics.js       rigid-body cube physics (gravity, friction, restitution, tumbling, stacking)
web/core/robot.js         FK/IK, limits, 43-D action layout
web/core/fake-groot.js    mock policy
web/core/hand-physics.js  solid arms: contact with table, bins and cubes; fingers that stop and fold
web/core/runner.js        episode loop, grasp contact, events, batch, manifest
web/core/interact.js      live disturbances: bump, throw back, drag
web/core/g1.js            Unitree G1 URDF kinematics, 7-DoF arm IK, Inspire 5-finger hands
web/core/raster.js        look-at camera + tiny RGBA rasterizer (same frames in browser and Node)
web/core/human-demo.js    synthetic human demo clips with ground truth and injected defects
web/core/lift3d.js        detection, fiducial calibration, 2D→3D lifting, cube-first segmentation
web/core/h2r.js           gates, retargeting, replay, dataset packaging, mock post-training, evaluation
web/ui/viewer.js          3D view + denoise trace
web/ui/app.js             controls, live loop, batch, exports, WebM recording
web/ui/recon-view.js      3D reconstruction view
web/ui/pipeline.js        pipeline page controller
web/mocap.html            body + hand mocap view (real video → 3D keypoints)
web/ui/mocap.js           MediaPipe pose + hand tracking, 2D overlay, 3D body skeleton, JSON export
web/teach.html            teach-by-demonstration view
web/ui/teach.js           webcam demos on a virtual table, train, run/evaluate in the sim
web/core/teach.js         demo segmentation, task matching, skill learning, skill policy, evaluation
web/human-arm.html        human-arm teleoperation view
web/ui/human-arm.js       webcam pose + pinch -> live G1 arm control in the physics sim
web/core/teleop.js        arm retargeting (calibration, mapping, clamping, grip) and the teleop policy
web/desk-arm.html         desk-arm view (4-servo kit)
web/ui/desk-arm.js        webcam, range training, sliders, 3D scene, real-arm controls
web/ui/desk-arm-model.js  3D model of the kit
web/ui/desk-arm-serial.js USB link to the Nano (Web Serial)
web/core/desk-arm.js      arm tracking, range fitting, joint angles, rod limits, servo pulses
web/core/desk-arm-physics.js  servo speed and load, cubes, claw contact, grab assist
web/ui/desk-arm-tracker.js  worker that runs the pose and hand trackers
web/core/desk-arm-linkage.js  where every link and rod of the kit is for a pose
web/assets/g1/            vendored G1 URDF, meshes, licence; g1-model.js is generated by tools/pack-g1.js
tools/pack-g1.js          mesh packer (node tools/pack-g1.js 1)
docs/archive/             earlier prototypes, kept for reference
test/*.test.js       node --test (run in this folder; no dependencies)
```

Present it as a prototype/emulator. Never present it as Isaac Sim, GR00T or real-robot results.
