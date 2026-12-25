# Dataset card: CODE RED VORTEX H2R-Sort (synthetic Studio clips)

**This card covers only the 30 synthetic clips rendered by the Studio. It does not describe the 18 real iPhone LiDAR clips: those are not part of this release, are kept out of git in `data/`, and show faces (get consent before showing them).**

## Summary
Synthetic human demonstrations of sorting red, blue and yellow cubes into matching bins, converted into Unitree G1 robot supervision.
Published in two formats: GR00T LeRobot v2.1 and Isaac Lab HDF5.

## Current release contents
| Field | Value |
|---|---|
| Human clips | 30 **synthetic** clips (10 layouts × 3 takes), marked SYNTHETIC on every frame; 6 carry injected defects to test the gates |
| Accepted episodes | clips that pass all quality gates; rejected clips are listed with reason codes in `validation/gates.json` |
| Robot data source | the Studio's own simulator, **not Isaac Sim** |
| Rate | 20 Hz rows; video 10 fps |
| State / action | `observation.state` float32[8], `action` float32[43] |
| Video key | `observation.images.scene_cam` (the pipeline's raster camera, not an Isaac render) |
| Splits | `train`: layouts 0–7, `val`: layouts 8–9 (no layout overlap) |
| Validation | 982 checks, including a structural diff against NVIDIA's `cube_to_bowl_5` sample |

## Planned release
Real filmed human demos (30–60 clips, ≥ 10 layouts) turned into Isaac Sim episodes, 42-D GR00T layout (`isaac/groot/DATA_CONTRACT.md`).

## Limits
Height is not observable from one camera (priors are used). Cube orientation is written as identity. The HDF5 `joint_position` is the 8-D reduced state.
No GR00T loader has been run on this output yet; the reference diff stands in for one.

## Licence
Apache-2.0 for the data produced by this project. Third-party material: see `THIRD_PARTY.md`.
