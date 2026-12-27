# H2R × Code Red Vortex implementation audit

Audit date: 2026-12-25 (workspace date)

## Scope and repository state

This compares executable source and connected runtime paths, not filenames alone. It is a software and source audit; it is not evidence that either app, phone, or physical robot was live-tested during this audit.

| Repository/ref | Exact commit | State |
|---|---|---|
| `hasini-m06/H2R`, `main` | `81c5c01be268f3d9e53a952f112525ab5cf4de1d` | Clean at inspection; current branch `main` |
| `tharunpista/code-red-vortex`, `main` | `6ac5fc1f0c9de781e7f83dac06d85f55dc52820a` | Verified through connected GitHub reader; local `codered/main` tree matches |
| `tharunpista/code-red-vortex`, `metal-arm` | `6ac5fc1f0c9de781e7f83dac06d85f55dc52820a` | Verified through connected GitHub reader; same commit/tree as `main` |

The two Vortex branch tips are identical at the verified SHA. The H2R tree has no `hardware/metal_arm/` directory. The local checkout is not shallow. Direct shell `git ls-remote` could not resolve GitHub in this environment; GitHub repository access verified the branch SHAs, and the already-present local Vortex ref supplied the source tree for inspection. No remote configuration or refs were changed. H2R remained on `main`; no commit, push, merge, cherry-pick, reset, or cleanup was performed.

H2R has Code Red Vortex ancestry in its own history and also carries `docs/code-red-vortex/` source documentation, but current source is not a literal copy. In the shared framework and most dataset/GR00T files, the diff is small (for example shell line-ending changes and one test expectation); Studio arm-follow files were deliberately removed and replaced by H2R desk-arm/workspace and H2R phone-live modules.

## Executive findings

1. **H2R has a real, separate iPhone RGB-D input path.** `ios/PhoneSensor/PhoneSensor/PhoneSensorApp.swift` captures ARKit RGB, `sceneDepth`, optional confidence, camera intrinsics, camera pose, and monotonic frame timestamp; it transmits H2R1 packets to `/ws/phone`. `backend/h2r/api/app.py` decodes the packet/depth, runs HSV cube detection and optional world-point projection, publishes latest telemetry, and serves a single MJPEG preview at `/api/phone/stream`. The dashboard consumes that stream and the existing `/ws` status channel. The code path exists; physical runtime connectivity was not verified as part of this source audit.
2. **H2R table coordinates are only planar and operator-calibrated.** `workspace_mm` comes from a four-corner image-to-table homography and contains X/Y only. `world_surface_m` is an ARKit world-frame surface point in metres. Neither means a full table-relative XYZ estimate. Cube dimensions, bin localization, occlusion classification, and an actual robot target transform are absent.
3. **Vortex’s `hardware/metal_arm/` was not transferred.** It is a distinct five-servo ESP32/PCA9685 aluminium arm with its own CAD, calibration, firmware, direct control, and simulation files. H2R `backend/h2r/robot/` is a separate, uncommissioned 4-position-joint model/simulation in millimetres and degrees. H2R `studio/web/core/desk-arm-metal.js` is a browser visual/kinematic model, not the Vortex hardware controller or its physical geometry/calibration.
4. **The Vortex Studio real-arm path was removed from H2R.** H2R replaced those pages/modules with desk-arm simulation/UI. Its Electron app explicitly denies Web Serial, and its API reports `hardware_enabled: false`; `/ws/agent` only accepts status and hello messages. This checkout must not be described as a connected physical metal-arm controller.
5. **The Vortex desktop human-arm simulation logic is largely retained, but this is not physical metal-arm mirroring.** Shared `studio/web/core/teleop.js` and `hand-physics.js` remain. H2R’s human-arm UI uses browser MediaPipe and its own G1 simulation route; the separate H2R backend teleop API maps observations to `SimulatedArm`. These paths are simulation-side and do not bridge to `hardware/metal_arm`.
6. **Both repos contain substantial offline/simulation/GR00T development code.** H2R’s dataset exporter constructs synthetic clips (`synthetic: true`, 30 deterministic clips by default) and exports GR00T/Isaac Lab structures; that is not, by itself, a dataset of human demonstrations or model training. There are also separate H2R iPhone spatial-capture offline tools (`McapSpatialSource` and `video_task.py`) and real evidence/log artifacts. Do not conflate those with the synthetic Studio exporter or claim an autonomous policy result without episode/checkpoint provenance.
7. **No behavior-changing integration was judged safe from this comparison.** The matching files already exist, the Vortex metal arm is incompatible, and moving it into H2R would touch protected physical/control boundaries and require hardware commissioning. This audit document is the only change made.

## Architecture and runtime paths

### H2R

* **Desktop entry/UI:** `studio/app/main.js` serves the packaged Studio app. The redesigned workspace routing lives in `studio/web/ui/workspaces.js` and the workspace nav/pages. `studio/web/ui/h2r-live.js` owns the H2R phone visualization.
* **Phone to dashboard:** iOS ARKit frame → H2R1 binary packet → `backend/h2r/api/app.py:/ws/phone` → `phone_protocol.decode_packet` and `decode_depth_payload` → `CubeVision.process` → `latest` status object → one `/api/phone/stream` MJPEG image plus the app’s `/ws` telemetry broadcast. Processing uses a latest-frame slot and drops an older result when a newer frame arrived.
* **Human motion:** browser camera/MediaPipe in `studio/web/ui/human-arm.js` and its worker → Studio-side `CR` teleop/simulation modules. Separately, `backend/h2r/teleop/` accepts structured landmark observations and updates the deterministic simulated arm through `backend/h2r/robot/simulation.py`. These are not a physical `metal_arm` command route.
* **Pick/sort:** `backend/h2r/sorting/planner.py` defines a preview state machine, but API `/api/sorting/preview` hard-sets `robot_calibrated=False` and passes `reachable=False`; `/api/sorting/confirm` always returns 409. The preview cannot actuate.
* **Learning:** the Studio export script runs the JS demo pipeline (`studio/tools/export-dataset.js`) and then the Python LeRobot/Isaac exporter (`studio/tools/groot_export/export.py`). The Isaac and `framework` trees also have separate simulation, adapters, GR00T client/evaluation, and video reconstruction paths.

### Code Red Vortex

* **Studio:** its real-arm UI (`studio/web/ui/real-arm.js`) connects the Vortex `arm-follow`/`real-arm` browser modules and the webcam tracking modules. This source is not in H2R’s current tree. Vortex also has the independent `hardware/metal_arm/` scripts/firmware/sim assets.
* **Hardware tree:** `hardware/metal_arm/follow.py`, calibration JSON, ESP32 sketches and `arm/` modelling are a standalone physical-control/commissioning family. They do not become part of H2R merely because Studio contains a `desk-arm-metal` renderer.
* **Framework, perception, and GR00T:** many module paths are shared with H2R. A module-name match still needs execution-path and data-contract review: H2R’s iPhone WebSocket is in `backend/h2r`, whereas `framework/perception/depth.py:ArkitStreamSource` explicitly raises as an unimplemented stub.

## File-level transfer matrix

`PROTECTED` marks operational code that this audit intentionally did not modify; the functional classification follows the listed status. “Present” means an equivalent and connected implementation for that specific function, not identical source.

| Function / source | Vortex | H2R destination | Status and finding | Safe recommendation |
|---|---|---|---|---|
| App/backend entry and HTTP API | Vortex Studio is primarily local web/Electron; standalone metal-arm scripts | `backend/h2r/api/app.py`, `studio/app/` | **DIFFERENT** — H2R adds FastAPI routes and distinct `/ws/phone`, `/ws`, `/ws/agent` contracts | Keep API boundaries separate; no controller import |
| Browser human teleop maths | `studio/web/core/teleop.js`, `hand-physics.js` | Same paths | **PRESENT** — shared source-level modules, simulation-oriented | Preserve and test in place |
| Vortex physical arm-follow UI | `studio/web/core/arm-follow.js`, `real-arm.js`; `studio/web/ui/real-arm.js`, `arm-tracker.js`, `arm-webcam.js` | No equivalent physical UI; `human-arm.js`, `desk-arm*.js` instead | **MISSING / DIFFERENT** — H2R UI routes to simulated embodiments and disallows serial | Do not restore or connect without exact hardware and safety review |
| H2R human webcam / G1 visualization | Vortex shared `teleop.js` plus original arm UI | `studio/web/ui/human-arm.js`, `desk-arm-tracker.js`, G1 simulation | **PRESENT / DIFFERENT** — MediaPipe pose/hand worker and sim; not Vortex metal arm actuation | Preserve; physical validation remains separate |
| Backend landmark mapping | No equivalent H2R API protocol | `backend/h2r/teleop/{pipeline,mapping,tracking}.py` | **PRESENT** for accepted API observations; **DISCONNECTED** from a live physical controller | Keep as simulation/API only |
| H2R1 live iPhone protocol | Vortex framework has a live adapter stub | `ios/PhoneSensor/`, `backend/h2r/phone_protocol.py`, `/ws/phone` | **PRESENT** — framing, RGB JPEG, optional metric depth/confidence, intrinsics, transform, timestamp | Preserve protocol and capture code |
| `framework` live iPhone adapter | `framework/perception/depth.py:ArkitStreamSource` stub | Same file | **MOCK / STUB** — raises `NotImplementedError`-style error; separate from working backend H2R1 route | Don’t route backend through it without designing a new adapter and tests |
| Offline spatial clip reader | `framework/perception/depth.py:McapSpatialSource` and video task | Same paths | **PRESENT** for recorded MCAP clips when optional deps/valid files exist; not live ingestion | Keep distinct from live stream |
| Live RGB-D cube detection | Vortex shared framework offline code; no H2R1 API | `backend/h2r/vision/{pipeline,depth,workspace}.py` | **PRESENT / PARTIAL** — HSV detections, bbox/centre/area confidence, nearest same-colour persistent IDs, optional depth world point | Don’t transplant alternate segmentation/geometry without data parity |
| Cube metric dimensions / occlusion / bins | Offline task estimates areas and targets in a captured task; not live H2R app API | No live equivalent in backend | **MISSING** — live API has neither reliable physical dimensions nor bin poses / occlusion state | Show unavailable; requires perception and calibration work outside UI-only scope |
| Table coordinates | Offline `video_task.py` builds a task table frame from recorded RGB-D and /tf | `WorkspaceMap` homography to X/Y mm | **DIFFERENT / PARTIAL** — H2R map is operator-entered planar XY only, no table Z | Keep separate frame labels; don’t merge transformations |
| H2R depth and ARKit world transform | No equivalent connected app stream in Vortex | `backend/h2r/vision/depth.py` | **PRESENT** — pinhole backprojection and ARKit camera-axis conversion + `T_world_camera` | Preserve; not table calibration |
| ArUco calibration | `framework/perception` uses recorded spatial clip /tf; no same live H2R calibration flow | `backend/h2r/vision/aruco.py` | **PARTIAL / DISCONNECTED** — detects markers but does not derive or set table/world transform | Do not call it a calibration solution |
| Robot Cartesian IK/FK | Vortex browser arm-follow has its own arm geometry/IK | `backend/h2r/robot/model.py` | **DIFFERENT / PARTIAL** — H2R generic base + planar 3 links, degrees/mm, geometry absent until commissioned | Never substitute Vortex lengths or limits |
| H2R sim trajectory/safety | Vortex browser physics and hardware simulation have separate assumptions | `backend/h2r/robot/{simulation,trajectory,safety}.py` | **PRESENT** for deterministic simulation gate and bounded timing; **not physical runtime** | Keep simulation contracts isolated |
| Sorting execution | Vortex demos/sim include scripted and policy routes | `backend/h2r/sorting/planner.py`, app preview/confirm routes | **MOCK / STUB / DISCONNECTED** for hardware: preview gates fail closed; confirm is 409 | Keep non-actuating until separately commissioned |
| Browser desk metal arm | Vortex includes arm geometry/control and other desk arm modules | `studio/web/core/desk-arm-metal.js`, associated renderer | **DIFFERENT** — presentation/kinematics model, not Vortex five-servo calibrated hardware | Don’t treat as hardware transfer |
| Physical Vortex metal arm | Complete `hardware/metal_arm/` tree | No destination | **MISSING / PROTECTED** — not present in H2R | Do not copy into H2R main as integration |
| Training/export pipeline | Vortex exporter and GR00T files | `studio/tools/{export-dataset.js,groot_export/}`, `studio/app/dataset-export.js`, `isaac/groot/` | **PRESENT / DIFFERENT** — executable exporters/validators and separate model paths; default Studio inputs are synthetic | Preserve provenance; do not claim human-derived training by default |
| Runtime checkpoint and evaluation | Vortex has G1 client/fake server and sim eval; also SO-101 routes | `isaac/groot/{policy_client.py,so101_eval.py,...}`, `framework/models/` | **PARTIAL / DISCONNECTED** — real server/checkpoint/environment are external prerequisites; fake server is explicitly fake; simulation evaluators are not physical execution | Report only runs with actual checkpoint/log/episode evidence |

## Perception and coordinate contract

### Live H2R phone path

1. iOS configures ARKit world tracking with `.sceneDepth` when the device supports it. A frame packet contains captured RGB JPEG, optional `float32` metres scene-depth, optional `uint8` confidence, depth dimensions, `fx, fy, cx, cy`, row-major `T_world_camera`, AR tracking state, and AR-session monotonic timestamp. The app limits frame rate and sends over a single WebSocket connection.
2. H2R1 parsing validates lengths and the depth layout. Backend `process_phone_frame` skips using depth unless ARKit tracking is `Normal`; it keeps detection on the original frame and rotates only the display preview for portrait orientation.
3. `CubeVision` detects colour blobs in HSV, computes the pixel centre and bounding rectangle, and reuses IDs by closest same-colour centre within 60 pixels. It obtains a 5×5-region median depth sample around the scaled point, filters invalid/zero and confidence codes below 1, then back-projects the pixel using intrinsics and transforms ARKit camera axes into the world frame.
4. Separately, if `CubeVision.calibrate()` has received four image/table corner pairs, a homography yields `workspace_mm: {x_mm,y_mm}`. This is an operator-defined planar map. There is no inferred Z, table plane, cube dimension, target-bin pose or table/world registration in that code.
5. `h2r-live.js` renders boxes/centres and labels table XY or ARKit world point distinctly. Missing values remain N/A; the panel explicitly calls visibility/occlusion and bin positions unavailable. It does not display a depth image because the public stream is RGB MJPEG and status only.

### Offline framework path

`framework/perception/depth.py` provides a synthetic `MockDepthSource`, an MCAP reader that joins recorded colour/depth/camera-info by timestamp and exposes `/tf` pose when found, and an explicit live `ArkitStreamSource` stub. `framework/perception/video_task.py` runs on spatial recordings: it backprojects a whole image to points, fits a table surface, derives a task table frame, finds coloured cube/paper blobs and times pick/place, and rejects missing pose/table/target or ambiguous cases. This is a recorded-demo task reconstruction path, not the H2R live API detector or an actuation target path.

Therefore: H2R genuinely has a live phone-to-backend RGB-D transport implementation in source, but no evidence of a live session in this audit; the `framework` adapter remains unimplemented. The API outputs world-frame points and optionally planar table-map X/Y. It does not provide full table XYZ. World coordinates cannot be compared directly to the table homography.

## Human tracking and control comparison

The H2R `studio/web/core/teleop.js` is shared with Vortex at the inspected commit. It includes landmark mapping/filtering, visibility checks, clutch anchoring, and hold behavior for loss. H2R’s `human-arm.js` loads browser MediaPipe pose and hand trackers in a worker and drives a software G1 view/simulation. Vortex’s arm-follow code maps a human right arm to its browser arm model and its `real-arm.js`/UI path has physical-servo mapping and commands. The latter files are absent in H2R.

H2R `backend/h2r/teleop/pipeline.py` is another, Python-side landmark-to-Cartesian path. It validates finite values and increasing timestamps, uses confidence gating, clutch mapping, low-pass filtering, and bounds a target in a configured XYZ workspace. Its caller updates `SimulatedArm`, not a hardware driver. The API’s default status says simulated/hardware disabled; agent websocket has `hardware_commands=False`. The presence of `backend/h2r/hardware/driver.py` does not connect it to this API path.

No physical gripper conclusion should be drawn from this source comparison. The Vortex metal-arm README documents the hardware and known uncertainties; H2R did not import its servo setup or calibration. Leave any physical gripper fit issue mechanical and separate.

## Physics, kinematics, and simulation

| Component | Code Red Vortex implementation | H2R implementation | Actual difference / missing functionality | Safe recommendation |
|---|---|---|---|---|
| Browser whole-scene physics | `studio/web/core/physics.js`, `physics-grasp.js`, `hand-physics.js`, `robot.js`: interactive browser simulation and object/grasp behavior | Shared Vortex modules plus H2R simulation/workspace modules | Shared code does not establish equivalence to a physical robot; scene-level contact/grasp behavior is separate from arm motor control | Preserve the existing Vortex-derived simulation, validate only against its declared scene |
| Desk metal-arm model | Vortex has the relevant browser model modules and its own arm-follow code | `desk-arm-metal.js`, `desk-arm-linkage.js`, `desk-arm-physics.js` and renderer | H2R visual arm math is an independently named desk model; no evidence that Vortex calibration/CAD constants or MCU driver are connected | Treat as visualization/simulation, not commissioned arm |
| Backend arm FK/IK | Vortex physical/browser arm models use a different joint definition and physical geometry | `backend/h2r/robot/model.py`: four positioning joints (base, shoulder, elbow, wrist pitch); link geometry is `None` until calibrated; values are mm/degrees | Different geometry and convention; H2R intentionally rejects uncommissioned geometry and out-of-limit solutions | Never copy Vortex physical link values/limits into H2R |
| Backend motion profile | No shared physical runtime with H2R | `trajectory.py`: trapezoid interpolation; `safety.py`: enabled/estop, timestamp freshness; `simulation.py`: deterministic IK/FK simulation | H2R is simulation only; no hardware driver attached | Keep fail-closed; no actuation integration from this audit |
| Metal-arm gravity/torque feasibility | `hardware/metal_arm/arm/physics.py` reads link definitions/masses and calculates gravity-only torque/feasibility/tipping estimates | No matching metal-arm calculation | Vortex file is an engineering static estimate (kg·cm servo torque, masses/lengths, gravity projection), not a runtime contact/dynamics simulator | Preserve as reference only; independently validate physical constants before any use |
| Metal-arm forward/inverse geometry | `hardware/metal_arm/arm/arm.py` and associated calibration/control code target a five-servo physical arm | H2R’s generic 4-axis `model.py` has no commissioned link geometry | Not interchangeable axes/units/limits or end-effector semantics | Do not combine IK solutions |
| Browser/fast RL physics | `hardware/metal_arm/sim/{arm.xml,model.py,params.py,sim.py,fast/}`; model-specific MuJoCo/fast sim and evidence | H2R `isaac/` has G1/So101/simulation paths and a separate backend simulation | Different robots, dimensions, objectives, timestep and state/action conventions. Metal-arm training snapshots/eval evidence cannot validate H2R runtime | Keep environment and reports separately labelled |
| Isaac metal-arm environment | `hardware/metal_arm/sim/isaac/{asset,env,eval,eval_mujoco,train}.py` and logs | `isaac/sim/`, `isaac/groot/` | Vortex metal-arm model is not an H2R asset; no transfer or control bridge | Any future port needs independent asset and unit parity tests, approval and hardware-in-loop plan |
| Contact, collision, actuator limits | Vortex has simulation/grasp modules and metal-arm simulation assets; these represent distinct models | H2R backend trajectory/safety does not model contact or hardware servo response | No unified contact/torque/collision guarantee across either app and the physical Vortex arm | Do not infer safety from visual simulation |

Specific equation-level observation: Vortex metal-arm `physics.py` computes static gravity loads from CAD-derived lengths/masses and link angles (gravity projections), then compares estimated torque to servo ratings; tipping uses a fixed assembly/mount estimate. It does not model dynamic torque, joint friction, contact impulses, servo saturation under a trajectory, feedback, or a calibrated physics solver. H2R backend `trajectory.py` interpolates a scalar trapezoidal profile and `simulation.py` applies the H2R model; neither is a physics model for that Vortex assembly. The browser grasp/contact system is yet another simulation layer. Combining these would mix geometry, degrees/radians, mm/metres, fixed-base assumptions, servo capabilities and task state without a valid adapter.

## Complete `hardware/metal_arm/` audit

This whole tree is present in Vortex `metal-arm` (which currently equals Vortex `main`) and absent from H2R.

| Vortex path | Role found in source/tree | H2R counterpart and status |
|---|---|---|
| `hardware/metal_arm/README.md`, `PARTS.md` | Assembly/operation documentation for the separate aluminium arm and components | No corresponding metal-arm docs; H2R `profiles/acrylic_arm.yaml` is a different arm profile (**MISSING / DIFFERENT**) |
| `arm/arm.py`, `arm/physics.py`, `arm/masses.json`, `arm/weigh.py`, `arm/cable_check.py` | Geometry, static torque/physics estimates, masses and cable/weight checks | No same geometry/model in H2R (**MISSING / PROTECTED**) |
| `arm/step/`, `arm/print/`, `freecad/`, `print/`, `paper_test/`, `pictures/` | CAD, fabrication and reference assets | Absent from H2R; not software integration material |
| `calibration.json`, `calibration.taught-backup.json` | Vortex physical-servo calibration/taught backup | Absent; must not be applied to another robot |
| `follow.py`, `test_follow.py` | Vortex Python webcam-follow/control/test path | H2R has different browser/backend simulation teleop; no compatible endpoint or physical wiring (**MISSING / DIFFERENT**) |
| `esp_servo_cal/esp_servo_cal.ino`, `arm_diag/arm_diag.ino` | ESP32 servo calibration and diagnostic firmware | Absent in H2R; copying or flashing is out of scope |
| `sim/arm.xml`, `sim/{model,params,sim,rl,score}.py`, results | MuJoCo/fast arm-specific simulation and training/evaluation artifacts | H2R Isaac/So101/G1 projects model other embodiments (**MISSING / INCOMPATIBLE**) |
| `sim/isaac/` | Arm-specific Isaac asset/environment/train/eval and run records | No metal-arm asset/environment in H2R (**MISSING**) |

The Vortex README documents an aluminium 5-servo arm using ESP32/PCA9685, separate from its other Raspberry Pi/3D-printed arm. It records that webcam following on the current physical metal arm had not been run as documented, mentions an intermittent base-servo issue, and says there is no joint/force/current feedback to detect a jam; with servos off, the arm can go limp, and startup pulses can move it. Those are material hardware limitations, not reasons to adapt H2R controls. There is no verified H2R physical connection to this tree.

## Data, training, model, and evaluation

* `studio/tools/export-dataset.js` synthesizes demo clips with `CR.demo.makeClip`, renders frames, runs the existing JS H2R reconstruction/episode pipeline, then writes staged records. Its manifest explicitly sets `synthetic: true` and `robot_type: 'unitree_g1_29dof_inspire (fixed base, mock control)'`. The default is 30 generated clips. This is a functional synthetic pipeline, not collected webcam demonstrations.
* `studio/tools/groot_export/export.py` creates raw/processed data, LeRobot v2.1 parquet/video and Isaac Lab HDF5; `validate.py` checks structure and injected defects. `studio/app/dataset-export.js` runs the two stages. It is executable when Node/Python and its optional Python dependencies are installed; this does not itself train a model.
* `framework/perception/video_task.py` is a distinct offline human video + iPhone MCAP task reconstruction pipeline. It extracts cube/table/target and event information from available recordings and writes task records. `McapSpatialSource` expects recorded aligned RGB/depth/camera info and `/tf`; source docs identify the format and exact stamp join. It is not a live adapter.
* H2R contains GR00T/Isaac scripts, conversion/validation, G1 and SO-101 evaluation, `PolicyClient`, fake-server/self-tests, checkpoint/environment prerequisites, and evidence/log files under `docs/evidence/`. `fake_server.py`, scripted models, replay modes, and expert-generated demonstrations must be labelled as mock/scripted/replay, not learned autonomous success.
* Existing saved evidence is heterogeneous: e.g. `docs/evidence/so101_arm/` includes scene samples, and `docs/evidence/g1_humanoid/` includes training/evaluation logs and artifacts. Presence alone does not identify the checkpoint, supervision source, physical-vs-sim mode, or success denominator for every claim. See each run’s metadata before aggregating.
* Vortex and H2R share much of `framework/`, `isaac/groot/` and export code. `git diff` at these refs reports only a small set of changes in those common paths (one test expectation and script line endings). That supports source transfer for the shared modules, but does not turn the metal-arm control/simulation into H2R components.

## Important missing or disconnected capabilities

1. **No H2R metal-arm package, hardware comms, or calibrated profile.** Studio serial access is denied, H2R API explicitly has `hardware_enabled=False`, agent messages cannot command actuators, and sorting confirmation is rejected.
2. **No live visualized depth map, bin pose, reliable cube dimension, visibility/occlusion, or six-axis table transform.** Some data exists in H2R1 transport, but it is not the same as a finished visualization/perception output.
3. **`ArkitStreamSource` in `framework/perception/depth.py` is a stub.** Do not use that fact to negate the separate iOS→FastAPI implementation; equally, do not claim the framework live source works.
4. **ArUco detection is not calibration.** Current marker detections do not populate the table map or camera extrinsics.
5. **Perception/planning/robot execution are not connected end-to-end.** Live cube results can be previewed; planning fails closed without commissioned calibration/reachability; no actuator route is attached.
6. **Dataset exporter’s default generated source is synthetic.** True iPhone recordings can feed a separate offline path if their data exists; the synthetic Studio path does not prove a human demo dataset exists or was used for a checkpoint.

## Transfer / integration decision and order

No source code was imported. On this evidence, there is no isolated Vortex component that is both missing, compatible with H2R’s arm/data contracts, and safe to add without crossing the protected physical boundary. The Vortex metal-arm source is a different physical embodiment and would require a new reviewed hardware adapter, calibration, limits, telemetry, safety behavior, and hardware testing. Copying it now would create a misleading second controller, not a completed integration.

If the project later authorizes a separate metal-arm integration, the safe sequence is: (1) document exact target hardware and ownership; (2) define a read-only device/telemetry contract; (3) build a no-hardware adapter and parity tests using that arm’s own units/calibration; (4) keep existing H2R teleop, H2R1, and robot code untouched; (5) add an explicitly non-actuating dashboard status view; (6) only after independent review, commission controls and test on the actual arm. Do not merge the two branch histories or transfer physical values as part of UI work.

## Files inspected

### H2R target

`backend/h2r/api/app.py`; `backend/h2r/phone_protocol.py`; `backend/h2r/vision/{aruco.py,depth.py,pipeline.py,workspace.py}`; `backend/h2r/teleop/{mapping.py,pipeline.py,tracking.py}`; `backend/h2r/robot/{model.py,calibration.py,simulation.py,trajectory.py,safety.py,profile.py}`; `backend/h2r/hardware/{agent_client.py,driver.py}`; `backend/h2r/sorting/planner.py`; `ios/PhoneSensor/PhoneSensor/PhoneSensorApp.swift`; `studio/app/{main.js,dataset-export.js}`; `studio/web/core/{teleop.js,hand-physics.js,desk-arm.js,desk-arm-metal.js,desk-arm-physics.js,desk-arm-linkage.js,physics.js,physics-grasp.js,robot.js}`; `studio/web/ui/{human-arm.js,desk-arm-tracker.js,desk-arm.js,h2r-live.js,workspaces.js}`; `framework/perception/{depth.py,geometry.py,tabletop.py,video_task.py}`; `framework/models/`; `framework/robots/`; `framework/tasks/`; `studio/tools/{export-dataset.js,groot_export/}`; `isaac/groot/`; `isaac/sim/`; `docs/evidence/`; `profiles/acrylic_arm.yaml`.

### Vortex reference

`studio/web/core/{arm-follow.js,real-arm.js,teleop.js,hand-physics.js,physics.js,physics-grasp.js,robot.js,desk-arm-metal.js,desk-arm-linkage.js,desk-arm-physics.js}`; `studio/web/ui/{real-arm.js,arm-tracker.js,arm-webcam.js}`; `hardware/metal_arm/README.md`; `PARTS.md`; `arm/{arm.py,physics.py,masses.json,cable_check.py,weigh.py}`; `follow.py`; `test_follow.py`; calibration JSON files; ESP32 diagnostic/calibration sketches; `sim/` including `sim/isaac/` and `sim/fast/`; shared `framework/perception/`, framework/runtime, Studio export, and `isaac/groot/` modules.

## Change and verification record

* **Created:** `docs/integrations/CODE_RED_VORTEX_COMPARISON.md` (this audit).
* **Modified:** no source, configuration, firmware, calibration, robot, physics, perception, protocol, or test files.
* **Protected state:** H2R working tree was clean at baseline; protected implementation remains byte-for-byte as committed at `81c5c01`. No physical, simulation, or training command was launched for this documentation-only audit. No test suite was run; there is no executable code change to validate.
* **Physical verification:** none. H2R robot/arm and gripper operation, Vortex metal-arm motion, phone hardware streaming, and any pick-and-sort execution require their respective actual equipment and explicit commissioning; this audit establishes only source-level behavior and contracts.

## Second-stage implementation — RGB-D spatial perception and preview

Baseline for this stage: H2R `main` at `81c5c01be268f3d9e53a952f112525ab5cf4de1d`. This section records local, uncommitted software changes after the comparison above; the original comparison remains a description of the audited baseline.

### Modules and data flow

* Added `backend/h2r/vision/spatial.py`. It validates depth/confidence/intrinsics/pose shapes, maps raw RGB polygons into the aligned sensor depth resolution, back-projects filtered samples to ARKit world metres, estimates a tabletop plane with deterministic RANSAC, and builds a right-handed operator table basis. Table-frame transforms are `world_to_table_m = axes_world.T @ (point_world_m - origin_world_m)`; table axes are matrix columns, and +Z is +X cross +Y. The fitted plane need not be level.
* Extended `CubeVision.process` with optional table frame and sensor timestamp. It continues producing existing RGB detections, IDs, bounding boxes, homography `workspace_mm`, and center-pixel `world_surface_m`. Added contour-region median `world_region_m`, valid depth/coverage/confidence metadata, table XYZ when valid, and explicit dimensions/visibility states. Dimensions only expose observed surface extents when sample/coverage/extent checks pass; these are not asserted as complete object measurements. Occlusion is explicitly `unknown`.
* Added `GET /api/phone/depth-stream`, a backend-encoded MJPEG stream independent from the original RGB stream and existing status WebSocket. It renders decoded positive finite depth with per-frame 5th–95th percentile mapping; low-confidence positive samples remain visible and are reported separately. No new phone connection, H2R1 change, client depth decode, or WebSocket was added.
* Added `POST`/`DELETE /api/vision/table-frame` and `POST`/`DELETE /api/vision/bins/{bin_id}` routes (bin POST is `/api/vision/bins`). Inputs are raw RGB pixels from the current sensor frame. Table fit needs a recent (`≤2 s`) RGB-D frame, ARKit tracking `Normal`, valid depth/pose/intrinsics, at least four table polygon points, and operator-selected origin/+X/+Y points. A failed fit returns an explicit 409/422. Bin ID/color/polygon are operator inputs; measured location is the median observed visible region, not an inferred opening or safe deposit pose.
* Table and bin records are in memory, expire after 600 seconds, and clear when the phone disconnects. Table recalibration clears bin records. Existing 2D homography remains separate. Current phone sensor values are not written back to iOS.
* Added `SortPlan.inspect()` as a pure read-only plan inspection. `/api/sorting/preview` resolves cube and bin IDs from backend state and emits the observation surface points, common-frame distance, readiness false, and rejection reasons. Values supplied by the dashboard cannot assert coordinates or calibration. Robot geometry/reachability is always unavailable; `/api/sorting/confirm` remains HTTP 409 and no hardware command path is invoked.
* Updated H2R LIVE to show RGB next to a colorized depth MJPEG, sensor range/valid pixel/confidence counts, 3D table-frame point selection, operator bin-region selection, bin overlays/cards, region-to-region distance, conservative dimensions, and non-actuating preview reasons. Click mapping accounts for the contained image’s letterbox and portrait rotation. The legacy four-point planar calibration stays available and separate.

### Changed files

`backend/h2r/vision/spatial.py` (new); `backend/h2r/vision/pipeline.py`; `backend/h2r/vision/workspace.py`; `backend/h2r/api/app.py`; `backend/h2r/sorting/planner.py`; `studio/web/h2r.html`; `studio/web/ui/h2r-live.js`; `tests/test_spatial.py` (new); `tests/test_pipelines.py`; `docs/H2R_RGBD_SPATIAL_API.md` (new); `docs/IMPLEMENTATION_STATUS.md`; `README.md`; this audit document.

### Limits and test status

The table frame is an ARKit session-world-to-operator-table presentation transform, not a robot-base transform. Frame age/tracking are checked, but gradual ARKit world drift cannot be independently observed by this code; recalibrate after relocalization/session changes. Bin position/dimensions are based on operator-selected visible depth regions and do not certify the bin opening or safe drop pose. Cube surface median is not a grasp center. Full object dimensions are unavailable unless the observed point cloud meets conservative surface-extent checks, and even then complete dimensions are not claimed. No automatic occlusion classifier, 3D object model, collision feasibility, robot reachability or actuator integration was added.

All added tests use synthetic depth/geometry fixtures, not a recorded iPhone session. `tests/test_pipelines.py tests/test_spatial.py` passed (31 tests). The broader `tests backend framework` Python selection exited successfully. The targeted Studio integration test and ESLint on the two changed Studio JS files passed; the full Studio `npm test` run was interrupted after it stopped producing output, so it remains incomplete. UI remains the same application and transport architecture; no hardware or physical verification is claimed.
