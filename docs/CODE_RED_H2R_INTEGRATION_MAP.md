# CODE RED VORTEX × H2R integration map

The source archive was `code-red-vortex-main (2).zip`. Its 367 non-conflicting files are incorporated at their original repository paths. The original application remains the Electron Studio in `studio/`; `codered.bat` starts the H2R API and then launches that Studio. The integration does not replace the Studio with the former React dashboard.

| Original CODE RED VORTEX source | H2R integration |
| --- | --- |
| `studio/app/main.js`, preload and private `app://code-red` scheme | Retained as the Electron application entry point; adds an H2R view route and preserves the Studio menu and navigation. |
| `studio/web/simulation.html`, `core/`, `ui/`, and G1 assets | Retained as the seeded CODE RED G1 simulator and its original pipeline, mocap, teach, human-arm, dataset, results and desk-arm simulation views. |
| Original `studio/web/human-arm.html` webcam/MediaPipe tracker | Retained for the CODE RED simulation, with an opt-in bridge that sends pose/hand landmarks to H2R's simulation-only observation endpoint after target preview is enabled. |
| `studio/web/h2r.html` and `studio/web/ui/h2r-live.js` | New CODE RED-styled sensor/perception view. It reads H2R status, controls and detections from FastAPI without introducing a second React application. |
| CODE RED Electron/Three.js dependencies in `studio/package.json` | Retained. H2R connection uses browser-standard `fetch`, WebSocket, SVG and MJPEG inside the existing Studio renderer. |
| Original `framework/`, `isaac/`, tools, docs, tests and assets | Copied from the archive to their original paths; available under the CODE RED project structure. |
| Original repository `README.md`, `pyproject.toml` and `.gitignore` | Root README and Python settings are merged with H2R's installable FastAPI package; the original files are preserved in `docs/code-red-vortex/source/`. The ignore rules are merged at the H2R root. |
| `backend/h2r/api/app.py` and `backend/h2r/phone_protocol.py` | Retained as the H2R service and unchanged H2R1 packet contract; exposed to the Studio at localhost. |
| `backend/h2r/vision/` and `backend/h2r/robot/` | Retained for RGB/depth detection, confidence, workspace mapping and simulation-only target reporting. The Studio view shows raw table and ARKit world coordinate fields separately. |
| `backend/h2r/hardware/agent_client.py` and `/ws/agent` | Retained as Pi status-only communication. No servo command interface is added to the Studio integration. |
| `ios/PhoneSensor/` | Retained unchanged; the installed iPhone app continues to use the H2R1 ready handshake and frame packet. |
| Existing H2R React dashboard in `frontend/` | Retained as source for rollback and existing browser workflow; `codered.bat` launches the CODE RED Studio instead. |

## Runtime and safety boundaries

- Start the integrated application with `codered.bat` on Windows. `start-h2r.ps1` reuses an existing API on port 8000 or starts FastAPI, then opens the original Studio. The API binds to `0.0.0.0` so an iPhone on the LAN can connect.
- The H2R preview corrects portrait-shaped RGB frames to landscape in the backend display copy. RGB detection, depth arrays, intrinsics and world transforms stay in raw sensor coordinates; SVG detections and calibration clicks map between display and raw pixels.
- The CODE RED seeded G1 simulator remains available from the original Studio. H2R's illustrative acrylic-arm simulation is shown separately and is clearly labelled as software geometry.
- H2R sorting remains blocked without commissioned robot calibration. Pi connection remains status-only. Electron's serial-port permission check denies Web Serial, so the copied desk-arm page can run its simulation but cannot issue physical USB servo commands.
- No table coordinates, robot geometry or servo calibration values were added. CODE RED's existing desk-arm estimates are labelled as estimates and are not imported as H2R calibration.

## Validation scope

Python H2R tests cover the H2R1 handshake, RGB/depth validation, detection and display-orientation behavior. CODE RED Studio uses its original `npm test` and `npm run lint` commands. A machine with Xcode and a connected iPhone is still required to verify the actual device orientation and reconnect behavior; no physical-device result is claimed here.
