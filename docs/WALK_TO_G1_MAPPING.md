# Human walk → Unitree G1: what is mapped, what is measured, what is missing

Scope: how a recorded human walk becomes a G1 joint trajectory, and what the G1 simulator can honestly show.
Sources are the CODE RED Finale pipeline (`2d-to-3d-pipeline/`) and its data. Nothing here claims a validated walk.

## 1. Status in one table

| Piece | State | Evidence |
|---|---|---|
| Human keypoints → G1 links (IK v1) | Built, pose only, root fixed | `2d-to-3d-pipeline/finale/retarget/g1_ik.py` (10 keypoints, 29 body joints) |
| SOMA motion → G1 joints (NVIDIA SOMA Retargeter, Newton IK) | Ran on the walk clip; exports a G1 CSV | `code-red-finale/data/gemx/retarget_out/walk_soma.csv`, `retarget.log` |
| Retarget quality over clips | 23 of 29 retarget reports pass; median per-frame error 2.3 cm on passing clips; 6 fail | `data/clips/*/retarget/report.json` |
| Root (walking) trajectory on the G1 | Exported but not validated, not balanced, not foot-contact checked | CSV root columns; no gait/contact check in repo |
| Physics walk on the G1 (balance, foot contact) | **Not built.** Needs the organisers' validated controller | `studio/web/core/humanoid-control.js` slot is empty |
| Simulator page for a walk | **Not built** (the Studio page only has a body slide) | `studio/web/humanoid.html` |

## 2. Frames, units and axes

| Stage | Frame | Position units | Rotation units | Joints |
|---|---|---|---|---|
| Human keypoints (`keypoints.npz`) | Z up, pelvis at robot height | metres | — | — |
| SOMA motion (`soma_bvh.py`) | SOMA base BVH | BVH file units | BVH Euler | 77 body joints + Root (`soma77_hierarchy.json`) |
| Retargeter CSV (`walk_soma.csv`) | Z up (root Z measured 76–85 cm, consistent with a G1 pelvis) | **centimetres** | root Euler **degrees** (xyz) | 29 body joints, **degrees** |
| mjlab / Unitree CSV (`to_mjlab_csv.py`) | Z up | metres | quaternion xyzw | 29 body joints, **radians** |
| G1 URDF | Robot frame: faces +z, left = +x (`studio/web/core/g1.js`) | metres | — | URDF names |

Checked: `to_mjlab_csv.py` divides position by 100 and converts joints with `deg2rad`; the walk CSV has 36 columns (Frame, 6 root, 29 joints) and 361 rows.

## 3. Joint map (29 body joints, URDF order)

The CSV header uses the URDF joint names, so no renaming is needed. Ranges below are from `walk_soma.csv`, in **degrees**, over the whole clip.

| Joint | Min | Max | Range |
|---|---|---|---|
| left_hip_pitch / roll / yaw | 5.6 / −4.6 / 5.2 | 13.9 / 1.1 / 14.6 | 8.3 / 5.8 / 9.4 |
| left_knee | −4.3 | 7.6 | 11.9 |
| left_ankle_pitch / roll | −18.8 / −8.0 | −7.6 / −3.8 | 11.2 / 4.2 |
| right_hip_pitch / roll / yaw | 4.4 / −1.2 / −8.6 | 11.7 / 4.4 / 0.3 | 7.3 / 5.6 / 8.9 |
| right_knee | −2.0 | 11.7 | 13.7 |
| right_ankle_pitch / roll | −18.5 / 6.2 | −5.6 / 11.1 | 12.9 / 5.0 |
| waist_yaw / roll / pitch | −12.8 / −9.1 / −10.1 | 15.0 / 12.4 / 6.9 | 27.8 / 21.6 / 17.0 |
| left shoulder pitch / roll / yaw | −116.8 / −5.7 / −19.9 | 17.4 / 52.6 / 59.0 | 134.2 / 58.3 / 79.0 |
| left elbow | 24.7 | 94.2 | 69.5 |
| left wrist roll / pitch / yaw | 23.7 / −18.5 / 7.4 | 46.4 / 10.4 / 33.6 | 22.7 / 28.8 / 26.2 |
| right shoulder pitch / roll / yaw | −111.9 / −58.1 / −61.0 | 12.2 / 5.2 / 21.4 | 124.2 / 63.3 / 82.4 |
| right elbow | 18.8 | 77.3 | 58.5 |
| right wrist roll / pitch / yaw | −45.7 / −17.3 / −33.2 | −9.2 / 12.4 / −9.9 | 36.6 / 29.7 / 23.3 |

Reading: the legs move only a few degrees each. The arms and waist carry most of the motion. A human walk with this little hip and knee motion would look stiff on a real robot, so the amplitude needs checking before any demo.

## 4. Keypoint map (IK v1, `g1_ik.py`)

| Human keypoint | G1 link |
|---|---|
| pelvis | pelvis |
| torso | torso_link |
| l_knee / r_knee | left_knee_link / right_knee_link |
| l_ankle / r_ankle | left_ankle_roll_link / right_ankle_roll_link |
| l_elbow / r_elbow | left_elbow_link / right_elbow_link |
| l_wrist / r_wrist | left_wrist_yaw_link / right_wrist_yaw_link |

Scope of v1: the root stays fixed; hands are not solved. Accuracy on synthetic poses is 3–9 mm. On real clips the per-frame error is in each clip's `report.json`.

## 5. Measured results on real clips

- **Retarget reports:** 29 clips, 23 pass, 6 fail. Median per-frame error on passing clips: 2.3 cm. Worst passing clip: 12.5% of frames with a keypoint unreached.
- **Walk clip (SOMA route):** 361 frames. Pelvis height 76.2–85.2 cm. Horizontal path 65 cm; net forward displacement 23 cm. Waist yaw up to 28° range.
- **Joint limits:** IK v1 reports frames at a joint limit on several clips (e.g. 61, 398 frames on two passing clips). These are not clipped out of the reports.

## 6. What is missing for a proper walk

1. **Balance and foot contact.** Nothing keeps the feet on the floor or the robot upright. The root trajectory is not checked against support.
2. **A validated controller.** The organisers' G1 standing/locomotion controller is the only accepted way to drive a walk. It is not in the repo or on disk (see the earlier audit).
3. **Amplitude check.** The walk's hip and knee range is small (≈8–14°). Before any demo, compare with the human source and decide if the gait is right.
4. **Failing clips.** Six reports fail: two are catastrophic (median error 7.2 and 7.3 m, every frame unreached); two fail at 3.2 cm with 23% of frames unreached; one fails at 2.2 cm with 18% unreached; one is a different report format (SOMA gate) with no error field. None of them may be used.
5. **Simulator playback.** The Studio humanoid page can show joint angles (kinematic playback) but has no walk to play yet.

## 7. Plan

1. **Kinematic playback (visual only):** load a passing clip's `walk_soma.csv`, convert with `to_mjlab_csv.convert`, and pose the G1 from its joint columns on the humanoid page. Label it "kinematic playback: not balanced, not validated". No physics.
2. **Measure before showing:** report foot-contact height and root path per frame from the same CSV.
3. **Walking proper:** only through the organisers' validated controller, once supplied, via `core/humanoid-control.js`.
4. **Physical G1:** not touched. Separate authorisation and safety validation required.
