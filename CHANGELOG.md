# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions: [SemVer](https://semver.org/).

## [Unreleased]
### Added
- 2D to 3D Pipeline (`2d-to-3d-pipeline/`): 2D video → 3D keypoints (RGB MoCap, GEM-X or MediaPipe) → G1 retarget (IK v1) → optional SuperMimic training and physics rollout, in a web app on port 8765. Has its own pytest suite. Stages that are not built yet are listed in its README.
- Studio: live 2D → 3D in the pipeline view, from a webcam or a recording, calibrated by clicking a sheet or a paper zone.
- Studio: Desk arm view (Ctrl+7). A 3D model of a 4-servo desk arm follows your right arm from the webcam, with range training and manual sliders. It can also drive the real arm over USB, but that is untested on hardware: only the simulated model has been exercised, and joint limits and pivot height are placeholders. Wrist tilt and twist are not copied.
- Studio: the desk arm's servos now have real speed limits and carry weight (estimated, not measured on the kit), and there are cubes and bins to sort, with optional grab assist. The base turns 180 degrees. Tracking runs in a worker, on the graphics chip when there is one.

### Changed
- Studio: the G1's visible 7-joint arms follow your upper arm and forearm directions, move within speed limits, and go around the body instead of through it. In Table control your right hand drives the robot's right arm across the whole table.
- Studio: picking and placing in the Human arm view is easier. The assist waits until your hand slows near a cube, marks its target with an arrow and frame, lifts before moving sideways, and keeps a held cube when tracking drops out. The 3D view looks down from above the robot's head, so its body no longer hides the cubes.

- Studio: the G1's fingers move like a hand's: they ease in and out, close one after another, and rest on a cube instead of trembling. Grips and copied arm motion are slower.
- Studio: the desk arm moves slowly and smoothly, grab assist remembers its cube, and the arrow keys, W/S and Space move it without a webcam.

### Fixed
- Studio: the G1's hands and forearms are solid. They used to pass through bins, table and cubes (fingers up to 42 mm into a bin); now the table and bins stop them, cubes are pushed, and fingers stop or fold at what they touch.
- Studio: the robot's arms are mapped relative to your torso, so a camera that looks down no longer bends them the wrong way. Copy my arms is the default mode in the Human arm view.
- Studio: with both hands in view, grab assist picked up two cubes and the arms blocked each other. It takes one at a time.
- Studio: the hand could stay closed over a cube forever after a missed grip, and fast commands could push a cube down into the table.
- Studio: with grab assist off, a pinch in Table control could never pick a cube up.
- Studio: two cubes lying close together could keep each other from coming to rest, so neither could be picked up or counted as sorted.

## [0.1.0] - 2026-12-14
### Added
- Merged `code-red` (as `studio/`) and `code-red-rev` (as `isaac/`) with their full histories.
- One-line installers (`install.ps1`, `install.sh`) and one-command launchers (`codered.bat`, `codered.sh`).
- CI (Studio tests, lint and coverage; dataset export tests; Isaac CPU tests; ruff), a manual GPU smoke-test workflow.
- Docker (`docker/`, `docker-compose.yml`) and a dev container.
- Docs: architecture, evaluation, troubleshooting, decision records, dataset and model cards.
- Apache-2.0 licence, security policy, contribution guide, issue and pull request templates, CODEOWNERS, Dependabot, pre-commit.
- `versions.toml` with every pinned external version.

### Changed
- Isaac statistics script reads logs from the repository's `logs/` folder instead of a machine-specific path.
