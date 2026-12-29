<h1 align="center">H2R × CODE RED VORTEX</h1>

<p align="center">
  <b>Human-to-robot teleoperation and vision sorting, watched by an iPhone and a laptop webcam.</b><br/>
  Plus <b>2D to 3D Pipeline</b>: a 2D video of a person in, a Unitree G1 motion out.
</p>

<p align="center">
  <a href="https://github.com/hasini-m06/H2R/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/hasini-m06/H2R/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11 | 3.12" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue">
  <img alt="Electron" src="https://img.shields.io/badge/studio-Electron%20%2B%20Three.js-47848f">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green">
</p>

```mermaid
flowchart LR
    phone["iPhone H2R1 app<br/>RGB + LiDAR depth"] -- "/ws/phone" --> api["H2R API<br/>FastAPI · :8000"]
    api --> studio["CODE RED Studio<br/>Electron · Three.js"]
    cam["Laptop webcam"] --> studio
    studio -- "simulated arm" --> sim["G1 and desk-arm simulation"]
    studio -- "Real arm view · Web Serial" --> esp["ESP32 servo arm"]
    video["RGB video"] --> finale["2d-to-3d-pipeline<br/>mocap → G1 retarget → SuperMimic"]
```

## Start here

| I want to… | Go to |
|---|---|
| Run the whole thing on Windows | [Run the integrated application](#run-the-integrated-application-on-windows) |
| Turn a video into a G1 motion | [2D to 3D Pipeline](#2d-to-3d-pipeline-video--3d-g1-motion) |
| See how the parts connect | [Integration map](docs/CODE_RED_H2R_INTEGRATION_MAP.md) |
| Check the sensor and API contracts | [Sensor and coordinate contract](#sensor-and-coordinate-contract) · [RGB-D spatial API](docs/H2R_RGBD_SPATIAL_API.md) |
| Know what changed | [CHANGELOG](CHANGELOG.md) |
| Contribute or report a security issue | [CONTRIBUTING](CONTRIBUTING.md) · [SECURITY](SECURITY.md) |
| Check licences | [LICENSE](LICENSE) · [THIRD_PARTY](THIRD_PARTY.md) |

## About

H2R now launches from the original CODE RED VORTEX Electron Studio. The Studio's desktop application, Three.js G1 simulation, human-video pipeline, mocap, teach-by-demonstration, human-arm, dataset, results and desk-arm simulation source remain in their original `studio/` structure. The original `framework/`, `isaac/`, tools, assets and documentation are also present.

H2R's FastAPI service, H2R1 iPhone receiver, RGB/depth vision pipeline, workspace calibration and simulation-only robot state remain in `backend/`, `ios/` and `profiles/`. The new CODE RED-style H2R view reads those services from the Studio's **View → H2R sensors and workspace** menu or with **Ctrl+9**.

## Tech stack

Versions are pinned in [`versions.toml`](versions.toml) where they matter for a run.

| Layer | Used for | Stack |
|---|---|---|
| **Backend** (`backend/`) | Phone protocol, vision, teleop, robot state API | Python 3.11–3.12 · FastAPI · Uvicorn · Pydantic · NumPy · SciPy · OpenCV (contrib, ArUco) · websockets · PyYAML · MediaPipe (optional tracking) |
| **Hardware** | Real arm driver (optional extra) | Adafruit CircuitPython PCA9685 and motor drivers |
| **Studio** (`studio/`) | Desktop app, G1 and desk-arm simulation, webcam and human-arm views | Electron 45.7 · Three.js 0.170 · MediaPipe Tasks Vision 0.10 · Node 20+ (CI on 22) · ESLint 9 |
| **Phone** (`ios/`) | iPhone RGB and LiDAR depth sender | Swift · Xcode project (ARKit) |
| **Frontend** (`frontend/`) | Previous browser dashboard, recovery path | React 18 · TypeScript 5.7 · Vite 6 · lucide-react |
| **Isaac** (`isaac/`) | Simulation tasks, dataset and policy tooling | Isaac Sim 6.2.0 · Isaac Lab (pinned commit) · GR00T N1.6 · PyTorch 2.7.1 (CUDA 12.8) · Python 3.12 (GR00T env 3.10) |
| **Framework** (`framework/`) | Pick-and-place, recording, tests | Python |
| **2D to 3D Pipeline** (`2d-to-3d-pipeline/`) | Video → 3D → G1 motion | FastAPI · Pinocchio (G1 IK) · OpenCV · MediaPipe · RGB MoCap, GEM-X and SMPL-X · SuperMimic on mjlab (MuJoCo) · three.js r160 viewer |
| **Quality** | Tests and CI | pytest 8 · httpx · Ruff (CI lint) · GitHub Actions (`.github/workflows/`) |
| **Delivery** | Containers and dev setup | Docker (`docker/`) · devcontainer · `codered.sh` / `codered.bat` launchers |

## Repository map

| Path | What it is |
|---|---|
| `backend/` | H2R FastAPI service (`h2r` package): vision, teleop, robot state, phone protocol |
| `ios/` | H2R1 iPhone sensor app (Swift) and its mock backend |
| `studio/` | CODE RED VORTEX Electron Studio: desktop app, Three.js G1 simulation, webcam and human-arm views |
| `frontend/` | Vite and TypeScript frontend |
| `isaac/` | Isaac Sim and Isaac Lab tasks, GR00T tooling, CPU-only CI tests |
| `framework/` | CODE RED VORTEX Python framework: pick-and-place, recording, tests |
| `2d-to-3d-pipeline/` | 2D video → 3D G1 motion pipeline, with its own README and tests |
| `profiles/` | Robot profiles (YAML) |
| `tests/` | H2R backend tests (`pytest`, configured in `pyproject.toml`) |
| `tools/` | Showcase scripts |
| `docs/` | Project docs, decision records (`docs/decisions/`), evidence |
| `docker/`, `.devcontainer/` | Container and dev-container setups |
| `results/`, `training/`, `backups/` | Run outputs and an archived snapshot (zip) |

Branches: `main` is the integrated line. Feature work goes on its own branch and lands on `main` by fast-forward or merge after CI passes.

## Run the integrated application on Windows

1. Set up the H2R Python environment and dependencies once:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -e ".[test]"
   ```

2. Run the integrated application:

   ```powershell
   .\codered.bat
   ```

   The launcher starts the H2R API on port 8000 (bound to the LAN for iPhone access) and opens CODE RED Studio. Studio dependencies install on first launch. If an H2R API is already listening on port 8000, the launcher reuses it.

3. In CODE RED Studio, open **View → H2R sensors and workspace**. The iPhone should connect to the laptop's LAN IPv4 address on port `8000` with the existing `/ws/phone` H2R1 protocol.

The original `studio/Start-CodeRed.bat` still launches CODE RED Studio by itself. Use root `codered.bat` for the integrated H2R API + Studio workflow.

## 2D to 3D Pipeline: video → 3D G1 motion

`2d-to-3d-pipeline/` turns an RGB video of a person into a 3D motion, retargets it to the Unitree G1, and (optionally) trains a SuperMimic tracking policy on it. It is a separate app from the Studio, with its own tests, and it calls the Studio, Isaac and framework code in this repo by path.

```bash
cd 2d-to-3d-pipeline
python -m finale.server        # http://127.0.0.1:8765
python -m pytest               # 42 passed, 1 skipped without local data
```

Which stages run end to end, and the external installs they need (RGB MoCap, GEM-X, SuperMimic, SMPL-X), are listed in [`2d-to-3d-pipeline/README.md`](2d-to-3d-pipeline/README.md).

## Integration map

See [CODE RED VORTEX × H2R integration map](docs/CODE_RED_H2R_INTEGRATION_MAP.md) for source-to-destination mapping, preserved CODE RED features, runtime boundaries and remaining device validation.

The app opens the updated Code Red simulation workspace. The Real arm view keeps the Code Red webcam-follow and direct ESP32 serial controls, with a separate robot-mounted iPhone RGB-D monitor for cube detections and available coordinates/dimensions. Vision data never issues servo commands. The Vision + LiDAR view retains table calibration, bin localization, and read-only pick/sort preview. The 3D table frame uses a fitted depth plane and operator-selected origin/+X/+Y anchors, independent of the legacy planar homography.

## Sensor and coordinate contract

- H2R1 remains `magic + metadata length + JSON + RGB JPEG + optional depth/confidence payload`.
- Portrait-shaped phone RGB frames are rotated clockwise into a landscape **display copy** in the backend. Cube detection, depth arrays, intrinsics and world transforms continue to use the original raw sensor orientation. The visible overlay and calibration selections map to and from raw pixels.
- ARKit world points are visible surface points in session-world metres. They are not cube centres or robot-base coordinates. The legacy homography yields planar XY millimetres. A distinct 3D operator table frame yields XYZ metres/mm after depth plane fitting and explicit axis anchors; both are kept separate from ARKit world coordinates and the robot base.
- Depth display is a server-encoded visualization of current metric depth. It uses a per-frame 5th–95th percentile color range; black pixels indicate non-finite or non-positive depth. Positive low-confidence samples remain visible and are counted separately. The displayed JPEG is not fed back into perception.
- Cube dimensions are reported only as observed surface extents when the RGB-D support passes minimum coverage checks; they are explicitly not treated as full object dimensions. Occlusion remains unknown.
- Bin regions and table calibration live in memory for the current phone session, expire after ten minutes, and clear when the phone disconnects or the table frame is recalibrated. Bin position is the median of the operator-selected visible depth region, not a verified safe deposit pose.
- The iOS project remains the existing `ios/PhoneSensor/PhoneSensor.xcodeproj`. The project was not modified for this integration.

## Physical safety

The H2R API and iPhone perception path do not issue servo commands; pick/sort remains preview-only. The separate Code Red Real arm page can send webcam-follow commands directly over Electron Web Serial to a selected ESP32 port using the upstream Code Red main implementation. The `metal-arm` branch has a different Real arm controller/UI; those implementations have not been reconciled. Physical operation has not been verified in this integration. Keep the operator at the power switch and verify the matching firmware and saved poses before any physical run. Table-frame calibration is only a sensor/world presentation transform and does not establish a robot-base or servo calibration.

See [H2R RGB-D spatial API](docs/H2R_RGBD_SPATIAL_API.md) for calibration steps, endpoint contracts, confidence gates, lifecycle and known limitations.

## Tests

H2R backend tests:

```powershell
python -m pytest -q
```

CODE RED Studio tests and lint, from its existing application package:

```powershell
npm test --prefix studio
npm run lint --prefix studio
```

The Python test suite uses software/synthetic fixtures. Testing the actual iPhone orientation, RGB/depth relationship and reconnect behavior still requires an iPhone and the Xcode-built app. No physical-device validation is claimed.

`frontend/` is retained as the previous browser dashboard and recovery path, but it is no longer the H2R launch application.

---

<sub>Licensed under Apache-2.0 (see [LICENSE](LICENSE)). Third-party components and their licences: [THIRD_PARTY.md](THIRD_PARTY.md). Built on CODE RED VORTEX, Isaac Lab, GR00T, MediaPipe, three.js and SuperMimic.</sub>
