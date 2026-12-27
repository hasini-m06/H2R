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

The H2R page displays the existing RGB preview alongside a colorized sensor-depth MJPEG view, cube detections, ARKit world points, and (after separate depth calibration) operator-table XYZ. The 3D table frame uses a fitted depth plane and operator-selected origin/+X/+Y anchors; it is independent of the legacy four-point planar homography. Operators can localize bin image regions from depth and request a read-only cube-to-bin preview. Physical robot reachability and execution remain disabled.

## Sensor and coordinate contract

- H2R1 remains `magic + metadata length + JSON + RGB JPEG + optional depth/confidence payload`.
- Portrait-shaped phone RGB frames are rotated clockwise into a landscape **display copy** in the backend. Cube detection, depth arrays, intrinsics and world transforms continue to use the original raw sensor orientation. The visible overlay and calibration selections map to and from raw pixels.
- ARKit world points are visible surface points in session-world metres. They are not cube centres or robot-base coordinates. The legacy homography yields planar XY millimetres. A distinct 3D operator table frame yields XYZ metres/mm after depth plane fitting and explicit axis anchors; both are kept separate from ARKit world coordinates and the robot base.
- Depth display is a server-encoded visualization of current metric depth. It uses a per-frame 5th–95th percentile color range; black pixels indicate invalid or low-confidence depth. The displayed JPEG is not fed back into perception.
- Cube dimensions are reported only as observed surface extents when the RGB-D support passes minimum coverage checks; they are explicitly not treated as full object dimensions. Occlusion remains unknown.
- Bin regions and table calibration live in memory for the current phone session, expire after ten minutes, and clear when the phone disconnects or the table frame is recalibrated. Bin position is the median of the operator-selected visible depth region, not a verified safe deposit pose.
- The iOS project remains the existing `ios/PhoneSensor/PhoneSensor.xcodeproj`. The project was not modified for this integration.

## Physical safety

Physical actuator execution remains disabled. Pi communication is status-only, the H2R API does not issue servo commands, and CODE RED Studio denies Electron Web Serial access. The original desk-arm simulation remains available. The table-frame calibration is a sensor/world presentation transform only; no robot-base or servo calibration values were introduced. The acrylic-arm profile remains uncommissioned. H2R sorting remains preview-only.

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
