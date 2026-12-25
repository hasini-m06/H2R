# H2R × CODE RED VORTEX

H2R now launches from the original CODE RED VORTEX Electron Studio. The Studio's desktop application, Three.js G1 simulation, human-video pipeline, mocap, teach-by-demonstration, human-arm, dataset, results and desk-arm simulation source remain in their original `studio/` structure. The original `framework/`, `isaac/`, tools, assets and documentation are also present.

H2R's FastAPI service, H2R1 iPhone receiver, RGB/depth vision pipeline, workspace calibration and simulation-only robot state remain in `backend/`, `ios/` and `profiles/`. The new CODE RED-style H2R view reads those services from the Studio's **View → H2R sensors and workspace** menu or with **Ctrl+9**.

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

## Integration map

See [CODE RED VORTEX × H2R integration map](docs/CODE_RED_H2R_INTEGRATION_MAP.md) for source-to-destination mapping, preserved CODE RED features, runtime boundaries and remaining device validation.

The H2R page displays iPhone connection and H2R1 status, RGB preview, receive FPS, backend decode/vision time, LiDAR depth and confidence payload information, cube detections and confidence, table/workspace and ARKit world points, workspace calibration, the H2R software arm pose, Pi status and safety state. Calibration corners are selected in the oriented preview and mapped back to raw sensor pixels before sending measured table coordinates to the existing API.

## Sensor and coordinate contract

- H2R1 remains `magic + metadata length + JSON + RGB JPEG + optional depth/confidence payload`.
- Portrait-shaped phone RGB frames are rotated clockwise into a landscape **display copy** in the backend. Cube detection, depth arrays, intrinsics and world transforms continue to use the original raw sensor orientation. The visible overlay and calibration selections map to and from raw pixels.
- ARKit world points are visible surface points in session-world metres. They are not cube centres or robot-base coordinates. Table coordinates are produced only after user-supplied workspace calibration.
- The iOS project remains the existing `ios/PhoneSensor/PhoneSensor.xcodeproj`. The project was not modified for this integration.

## Physical safety

Physical actuator execution remains disabled. Pi communication is status-only, the H2R API does not issue servo commands, and CODE RED Studio denies Electron Web Serial access. The original desk-arm simulation remains available. No table, robot-base or servo calibration values were introduced; the acrylic-arm profile remains uncommissioned. H2R sorting remains preview-only.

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
