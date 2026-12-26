# Code Red Vortex → H2R integration audit

Audit date: 2026-12-26 (refreshed after latest upstream fetch)

## Scope and starting state

- Workspace: `H2R`, branch `main`.
- Starting checkout was clean at `561422d` (`Reduce H2R live video latency`), parent `21ccc27` (`Integrate Code Red Vortex with H2R`).
- Configured `origin` is `https://github.com/hasini-m06/H2R.git`; it is not the requested upstream.
- Initially fetched `1a2078c` (`feat(studio): solid arms and fingers; hands no longer pass through bins, table or cubes`). On the latest refresh, fetched `395d4bf1941241c1621f5c1ea553cda189b6a007` (`feat(studio): human-like finger motion, calmer humanoid control, smooth and easier desk arm`).
- Latest checked upstream is `79903a9fe005cf13671e2ef6ab4e7cfb66753bd0` (`docs: add training videos as individual MP4 files`).
- The repositories have unrelated Git roots. No Git merge or pull was run; upstream file changes were integrated in the existing H2R checkout.

## Actions taken

1. Confirmed the initial H2R working tree was clean and recorded branch/remotes.
2. Fetched the requested upstream without changing `origin`.
3. Compared upstream to H2R: 78 modified paths, 21 additions and 62 deletions. Upstream also changes executable mode on nine shell scripts.
4. Copied shared upstream files and additions while retaining files deleted by upstream. Kept the H2R root README, `.gitignore`, architecture document, Windows launcher and Python package configuration.
5. Merged Electron navigation manually: the new Proof page and updated menu remain available, the H2R sensors page remains in the menu, and Web Serial remains denied.
6. Did not create a commit. Imported work remains in the working tree.

7. On the latest refresh, compared `395d4bf` to `1a2078c`; upstream had 16 modified files, with no additions or deletions. Applied all 16 updated files. This adds more human-like finger motion, calmer humanoid control and smoother desk-arm movement, plus their tests and documentation.
8. Checked the next upstream update at `79903a9`. It only adds a `training/` evidence collection (videos, logs, run records and photos) and modifies upstream `README.md` and `docs/DATA.md` to link/document that collection. No runtime or physics source changed. These assets and docs are not needed for H2R, so none were copied.

## What changed

### Studio physics and interaction

- Updated desk-arm simulation to support the newer arm configurations and added the metal desk arm model.
- Added solid hand/finger collision behavior and updated shared cube physics and grasp/interaction code. Upstream describes this as preventing hands passing through cubes, bins and the table.
- Updated desk-arm, human-arm, G1, live 3D, teleoperation and viewer code to use the newer simulation and interaction behavior.
- Added the Proof page and run-record flow, layout/navigation support, results links, and desk-arm and human-arm evaluation tools.
- Updated Studio pages, fixtures and tests for these features.

### Isaac / GR00T

- Updated front-recording, simulator common code, scene/recorder paths, G1 sort configuration, policy client, dataset conversion/validation, training and serving scripts.
- Added per-run record support and related tests; revised handover diagnostics, run counters, evaluation handling, held-out reporting and fixtures.
- The upstream history also adds episode scoreboards, run metadata/checkpoint sidecars, variation flags and camera inset support.

### H2R integration and safety

- Imported upstream Proof navigation, app routes and repo-file allowlist additions.
- Restored the H2R sensors page route at `Ctrl+9`; kept `studio/web/h2r.html` and `studio/web/ui/h2r-live.js`.
- Kept the H2R physical-actuation boundary: Electron rejects Web Serial permission and returns no selected port. The new desk-arm hardware connection is therefore unavailable in this H2R build; its simulation and UI updates are present.

## Differences intentionally retained

All 62 paths deleted by upstream were retained. These are H2R backend/package files, integration docs, the prior frontend, iOS app/backend, the acrylic profile, H2R launcher, and H2R Studio page/client. The full deletion-path inventory is below.

The root `README.md`, `.gitignore`, `docs/ARCHITECTURE.md`, `codered.bat` and `pyproject.toml` were not replaced by upstream versions. Their H2R launch, packaging and repository context were retained. The `studio/app/main.js` file is a deliberate merge: new upstream Proof navigation plus restored H2R navigation and the H2R Web Serial denial.

`isaac/stats.csv` differs in fetched Git objects due to CRLF line endings. The local clean conversion produces the same normalized content as the starting checkout; no metric data change was integrated.

## Verification and caveats

- No test or runtime commands were run. This audit is a source/tree comparison, not a runtime validation.
- `git diff --check` reported no whitespace errors; Git emitted routine Windows CRLF normalization warnings.
- Nine upstream shell files gained executable mode (`100644` → `100755`). The Windows working tree did not apply these mode changes.
- The update is uncommitted. The histories remain unrelated, and the fetched SHA is recorded through `FETCH_HEAD`; retain upstream SHA `1a2078c2bec79e43f4f53f7ad74ac7408cf6796a` if creating a later merge/commit.
- Latest fetch `395d4bf1941241c1621f5c1ea553cda189b6a007` is now the integration reference. The 16-file delta from the previous fetch was copied; `git diff --check` remained clean. Tests were not run.
- The latest check found `79903a9fe005cf13671e2ef6ab4e7cfb66753bd0`; no files from that commit were imported because its changes are optional training evidence and upstream-only documentation.

## File inventory

### Changed tracked files in this workspace

```text
CHANGELOG.md
framework/README.md
framework/models/mock.py
isaac/groot/DATA_CONTRACT.md
isaac/groot/fake_server.py
isaac/groot/g1_pipeline.sh
isaac/groot/g1_sort_config.py
isaac/groot/policy_client.py
isaac/groot/serve.sh
isaac/groot/to_lerobot.py
isaac/groot/train.sh
isaac/groot/validate_dataset.py
isaac/sim/common.py
isaac/sim/demo_variants.py
isaac/sim/record_front.py
isaac/sim/recorder.py
isaac/sim/scene.py
isaac/tests/fake_isaac.py
isaac/tests/test_demo_variants.py
isaac/tests/test_g1_pipeline.py
isaac/tests/test_record_front.py
isaac/tests/test_selftests.py
studio/README.md
studio/app/main.js
studio/app/repo-files.js
studio/test/g1.test.js
studio/test/interact.test.js
studio/test/live3d.test.js
studio/test/realism.test.js
studio/test/results.test.js
studio/test/sim.test.js
studio/test/teleop.test.js
studio/tools/live3d_eval/eval.js
studio/web/core/desk-arm-physics.js
studio/web/core/desk-arm.js
studio/web/core/fake-groot.js
studio/web/core/g1.js
studio/web/core/h2r.js
studio/web/core/interact.js
studio/web/core/live3d.js
studio/web/core/physics-grasp.js
studio/web/core/physics.js
studio/web/core/results.js
studio/web/core/robot.js
studio/web/core/runner.js
studio/web/core/teach.js
studio/web/core/teleop.js
studio/web/dataset.html
studio/web/desk-arm.html
studio/web/human-arm.html
studio/web/mocap.html
studio/web/pipeline.html
studio/web/results.html
studio/web/simulation.html
studio/web/teach.html
studio/web/ui/app.js
studio/web/ui/desk-arm-model.js
studio/web/ui/desk-arm.js
studio/web/ui/human-arm.js
studio/web/ui/pipeline.js
studio/web/ui/recon-view.js
studio/web/ui/results.js
studio/web/ui/viewer.js
```

### Upstream-added files integrated

```text
isaac/sim/run_record.py
isaac/tests/test_run_record.py
studio/test/desk-arm-metal.test.js
studio/test/fixtures/run-record.json
studio/test/layout.test.js
studio/test/run-record.test.js
studio/tools/desk_arm_eval/eval.js
studio/tools/desk_arm_eval/prepare.py
studio/tools/groot_export/reference/cube_to_bowl_5/episode_000000.parquet
studio/tools/human_arm_eval/eval.js
studio/tools/human_arm_eval/prepare.py
studio/tools/human_arm_eval/track.js
studio/tools/live3d_eval/reference.json
studio/web/core/desk-arm-metal.js
studio/web/core/hand-physics.js
studio/web/core/layout.js
studio/web/core/run-record.js
studio/web/proof.html
studio/web/ui/desk-arm-metal-model.js
studio/web/ui/nav.js
studio/web/ui/proof.js
```

### Upstream-deleted files retained in H2R

```text
backend/h2r.egg-info/PKG-INFO
backend/h2r.egg-info/SOURCES.txt
backend/h2r.egg-info/dependency_links.txt
backend/h2r.egg-info/requires.txt
backend/h2r.egg-info/top_level.txt
backend/h2r/__init__.py
backend/h2r/api/app.py
backend/h2r/hardware/agent_client.py
backend/h2r/hardware/driver.py
backend/h2r/phone_protocol.py
backend/h2r/robot/calibration.py
backend/h2r/robot/model.py
backend/h2r/robot/profile.py
backend/h2r/robot/safety.py
backend/h2r/robot/simulation.py
backend/h2r/robot/trajectory.py
backend/h2r/sorting/planner.py
backend/h2r/teleop/mapping.py
backend/h2r/teleop/pipeline.py
backend/h2r/teleop/tracking.py
backend/h2r/vision/aruco.py
backend/h2r/vision/depth.py
backend/h2r/vision/pipeline.py
backend/h2r/vision/workspace.py
backups/H2R-pre-CODE-RED-integration.zip
docs/CODE_RED_H2R_INTEGRATION_MAP.md
docs/COORDINATES_AND_CALIBRATION.md
docs/HARDWARE_COMMISSIONING.md
docs/IMPLEMENTATION_STATUS.md
docs/PI_AGENT.md
docs/REFERENCE_IMPLEMENTATIONS.md
docs/ZIP_ARCHITECTURE_ASSESSMENT.md
docs/code-red-vortex/source/README.md
docs/code-red-vortex/source/gitignore.txt
docs/code-red-vortex/source/pyproject.toml
frontend/index.html
frontend/package-lock.json
frontend/package.json
frontend/src/main.tsx
frontend/src/style.css
frontend/tsconfig.json
frontend/tsconfig.tsbuildinfo
frontend/vite.config.ts
ios/PhoneSensor/Info.plist
ios/PhoneSensor/PhoneSensor.xcodeproj/project.pbxproj
ios/PhoneSensor/PhoneSensor.xcodeproj/xcshareddata/xcschemes/PhoneSensor.xcscheme
ios/PhoneSensor/PhoneSensor/Assets.xcassets/AppIcon.appiconset/AppIcon.png
ios/PhoneSensor/PhoneSensor/Assets.xcassets/AppIcon.appiconset/Contents.json
ios/PhoneSensor/PhoneSensor/Assets.xcassets/Contents.json
ios/PhoneSensor/PhoneSensor/Info.plist
ios/PhoneSensor/PhoneSensor/PhoneSensorApp.swift
ios/PhoneSensor/PhoneSensorApp.swift
ios/PhoneSensor/README.md
ios/PhoneSensor/TestBackend/requirements.txt
ios/PhoneSensor/TestBackend/run_mock_server.py
ios/PhoneSensor/TestBackend/test_protocol.py
profiles/acrylic_arm.yaml
start-h2r.ps1
studio/web/h2r.html
studio/web/ui/h2r-live.js
tests/test_core.py
tests/test_pipelines.py
```
