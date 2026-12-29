# Third-party components

| Component | Use | Licence | Details |
|---|---|---|---|
| NVIDIA Isaac Sim 6.2 | simulator (`isaac/`); downloaded at setup, not redistributed | NVIDIA Omniverse License Agreement | [`isaac/THIRD_PARTY.md`](isaac/THIRD_PARTY.md) |
| NVIDIA Isaac Lab | robot configs, Pink IK action, pick-and-place env | BSD-3-Clause | [`isaac/THIRD_PARTY.md`](isaac/THIRD_PARTY.md) |
| NVIDIA Isaac-GR00T N1.6 | policy tooling (`isaac/groot/`); not redistributed | see upstream | [`isaac/THIRD_PARTY.md`](isaac/THIRD_PARTY.md) |
| NVIDIA `cube_to_bowl_5` sample metadata | reference for dataset validation (`studio/tools/groot_export/reference/`) | see upstream | Isaac-GR00T repository |
| Unitree G1 URDF and meshes | robot model in the Studio | BSD-3-Clause | [`studio/web/assets/g1/LICENSE`](studio/web/assets/g1/LICENSE), commit in `SOURCE_COMMIT` |
| Unitree G1 Inspire USD | robot model in Isaac Sim; loaded from NVIDIA's asset server | BSD-3-Clause or MPL-2.0 (unconfirmed) | [`isaac/THIRD_PARTY.md`](isaac/THIRD_PARTY.md) |
| three.js 0.170.0 | 3D rendering | MIT | npm |
| Google MediaPipe Tasks Vision | pose and hand tracking | Apache-2.0 | npm; models in [`studio/web/assets/models/`](studio/web/assets/models/README.md) |
| Electron 45 | desktop app shell | MIT | npm |
| Sample videos | body mocap view | CC BY 3.0 and others | [`studio/web/assets/videos/README.md`](studio/web/assets/videos/README.md) |
| JHU CoSTAR Block Stacking Dataset | optional real pick-and-place data, not in git | CC BY 4.0 | `studio/data/costar/ATTRIBUTION.md` after download |
| numpy, pandas, pyarrow, h5py, opencv-python | dataset export | BSD / Apache-2.0 | `studio/tools/groot_export/requirements.txt` |
| three.js r160 (vendored) | 2D to 3D Pipeline 3D viewer | MIT | [`2d-to-3d-pipeline/finale/web/vendor/three/LICENSE-three.txt`](2d-to-3d-pipeline/finale/web/vendor/three/LICENSE-three.txt) |
| MediaPipe pose landmarker models (lite, heavy) | pose backend in 2D to 3D Pipeline | Apache-2.0 | `2d-to-3d-pipeline/models/` |
| SuperMimic (HybridRobotics, UC Berkeley) | tracking policy training; external checkout, not bundled | Apache-2.0 | [`2d-to-3d-pipeline/README.md`](2d-to-3d-pipeline/README.md) |
| RGB MoCap, GEM-X | video → body motion; external installs, not bundled | see upstream | [`2d-to-3d-pipeline/README.md`](2d-to-3d-pipeline/README.md) |
| SMPL-X body model | body mesh; not bundled, licence-restricted | see upstream | [`2d-to-3d-pipeline/README.md`](2d-to-3d-pipeline/README.md) |
