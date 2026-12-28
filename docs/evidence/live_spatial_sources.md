# Live spatial dashboard data sources

Inventory checked in this checkout on 2026-12-28. Paths below refer to existing files; no footage was copied or generated for this inventory.

| Source | Available records | Usable content | Not available from these records |
|---|---:|---|---|
| User-provided Code Red Vortex archive extracted beside the archive in Downloads | 14 top-view clips (`top_01`–`top_14`), 18 front-view clips (`front_01`–`front_18`), and 2 standing clips. `training/README.md` identifies the top/front videos as the team’s own recordings of people sorting paper cubes. | Original MP4s used directly by the existing RGB upload/replay path; no raw video was copied into this checkout. | No per-frame ruler measurements or RGB calibration sidecars were found beside these MP4s. |
| `studio/web/assets/videos/*.webm` | 8 downloaded real human/hand clips: `body-deadlift`, `body-shoulder-press`, `body-squat`, `hand-wave`, `sign-alphabet-ghana`, `nsl-my-dear-friend`, `nsl-tomorrow-tuesday`, `nsl-yes-i-am-a-woman` | RGB video for MediaPipe pose/hand replay. The three exercise clips are full body; five clips emphasize hands/signing. | Metric depth, camera intrinsics, camera pose, table calibration, cube/bin ground truth. These are not H2R pick-and-sort recordings. |
| `studio/data/export/raw/human_demos/clip_000`–`clip_029/` | 30 rendered clips, 320×240 at 10 fps (120–136 frames each); each has `meta.json` and `ground_truth.parquet` | RGB plus simulator-generated hand/cube/phase truth for regression and dataset pipeline checks. Every `meta.json` says `synthetic: true`. | Physical measurements, sensor depth, intrinsics, ARKit pose. Do not count these as captured human demonstrations. |
| `studio/data/export/processed/groot_lerobot/` | 24 episodes, 5,525 frames at 20 fps; 320×240 `observation.images.scene_cam` RGB | Exported RGB, reduced robot observation state and 43-D action records from the synthetic demo/export pipeline. Metadata identifies fixed-base G1 mock control. | Depth map, RGB camera intrinsics, camera pose, physical G1 telemetry or full joint state. |
| `studio/data/export/validation/` | Existing `report.json` (982 checks) and `gates.json` | Structural and provenance validation for the generated exports. | Physical camera accuracy or hardware validation. |
| iPhone `PhoneSensor` app → backend `/ws/phone` | Live H2R1 only; no saved phone recording found in this checkout | RGB JPEG; optional float32 metric depth and uint8 confidence; `fx, fy, cx, cy`; row-major `T_world_camera`; ARKit tracking state; AR-session timestamp. The app labels its clock `ar_session_monotonic_seconds`. | No offline phone RGB-D/MCAP file is present to replay here. |

The repository documents an `.zip` containing `recording.mcap` as an input to `studio/tools/live3d_eval/prepare.py`; no `.mcap` or recording zip is present in this checkout. The `studio/data` exports are local/ignored data, so the file inventory may differ on another machine.

## RGB-only replay check

Five spread-out frames from each of the eight downloaded `.webm` clips were decoded and passed to the existing backend `CubeVision` legacy path with depth omitted. Of 38 frames decoded, it returned 135 RGB colour/shape candidates in total. These are candidate counts, not verified cubes; the clips show people/signing rather than the target cube scene. This confirms that RGB-only human footage cannot validate cube precision, metric depth, or table coordinates. Sample processing time was roughly 51–232 ms per frame on this machine; it is not a live-stream throughput benchmark.

After the user supplied the full Code Red Vortex archive, sampled frames from `top_01.mp4` and `front_01.mp4` were passed directly through the existing `live3d` RGB tracker; the MP4s were not copied. The smoke check used a manually selected colored target patch and the pipeline’s nominal 10.5 cm zone size, so it is not an independently measured calibration. On 86 sampled top-view frames, the tracker found resting/placed cubes but no carried state without hand landmarks. On 95 sampled front-view frames, it reported carried states for yellow and lime cubes; estimated Z rose from the 0.025 m resting half-edge to about 0.157 m and 0.163 m. These carried heights are RGB estimates and have no ruler ground truth in this test; they are not accuracy claims.

## Coordinate and timestamp rules

- Phone depth is in metres in ARKit camera coordinates; ARKit camera pose maps camera points to ARKit world. These clocks and frames stay named and separate.
- The operator table frame is unavailable until the operator calibrates it from live phone depth. Table coordinates are never inferred from the planar RGB homography.
- Bin coordinates are visible-surface estimates in the calibrated table frame and only exist after operator region selection and localization.
- `CubeVision` exposes a visible-surface point/region and visible-surface distance. It does not infer a physical cube centre or camera-to-centre distance from a single observed surface.
- Studio MediaPipe/G1 state is local to the Code Red Studio human-arm page. It is not currently part of the H2R backend status payload. MediaPipe body-relative coordinates, Studio G1 simulation coordinates, ARKit world, operator table and robot-base coordinates must not be combined.
- The RGB reconstruction uses the calibrated tabletop frame, displayed as X right, Y near-to-far, and Z above the table in metres. Resting height uses the known cube size; carried height comes from the existing RGB outline/hand-scale temporal fit and may have large uncertainty. Coordinate labels identify it as an estimate; LiDAR is not a reconstruction dependency.
- RGB-only replay through `CubeVision` has no metric depth, camera pose or table frame. Its cube output is not evidence of LiDAR localization.
