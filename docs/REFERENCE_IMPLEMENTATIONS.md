# Reference implementations

Reviewed public project descriptions and architectures on 2026-12-23. H2R implements the cited concepts independently; no reference source files were copied verbatim.

| Reference | Inspiration used in H2R | H2R modules |
|---|---|---|
| [Dum-E](https://github.com/agnaybakshi/Dum-E/tree/base-upgrade) | Normalized hand features, clutch-like control, filtering and calibration concepts. No root license was established; no code copied. | `backend/h2r/teleop/` |
| [Hand Teleop](https://github.com/Hypothalmuss/hand-teleop) (MIT) | Re-anchoring clutch, separation of hand tracking/mapping, loss hold and workspace safety. Original architecture remains independent. | `backend/h2r/teleop/`, `robot/safety.py` |
| [Keyframesfound robotic arm](https://github.com/keyframesfound/robotic-arm) (MIT) | Isolated Pi/PCA9685 driver boundary; direct human-angle mapping intentionally not adopted. | `backend/h2r/hardware/` |
| [AACV](https://github.com/phampaul07/AACV---Autonomous-Arm-with-Computer-Vision) (MIT) | ArUco/homography, HSV segmentation, centroid and preview/dry-run workflow. No SO-101 geometry or code copied. | `backend/h2r/vision/`, `sorting/` |
| [Sallu-K Vision-Guided Robotic Arm](https://github.com/Sallu-k/Vision-Guided-Robotic-Arm) (MIT) | Modular camera-to-workspace mapping and reachable pick/place planning. | `backend/h2r/vision/`, `sorting/` |
| [Physical AI](https://github.com/paulms77/physical-ai) (MIT) | Phone as sensor gateway, RGB plus intrinsics/world pose and laptop-side perception. | `ios/PhoneSensor/` |

MIT inspiration does not mean source was copied. If code is later copied or adapted, retain that source's copyright and license notice beside the adapted component.
