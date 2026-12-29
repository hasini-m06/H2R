# Real human demonstration package

## QA result

- Clips with explicit PASS for all four gates and verified real-human provenance: **0**.
- Approved clips with usable reconstruction and tracking outputs: **0**.
- Approved clips missing one or more expected source/output files: **0**.
- Verified layouts among approved clips: **0**.

## Available data

- Packaged data types: none.
- Every included clip has explicit PASS verdicts for perception, retarget, physics, and integrity.
- Simulator-generated robot rows are excluded from this real-human dataset.
- Splits are unassigned: fewer than three verified layouts are available.

## Gaps and limits

Only records whose source metadata explicitly sets `synthetic` to `false` can enter this package. The repository's checked-in/local Studio export is documented as synthetic; no live `live-2d-3d*.json` or `h2r-dataset-live*.json` export was found in the repository or Downloads during this build. Therefore no synthetic Studio record is counted as a real human demonstration. Unknown provenance, missing QA verdicts, and non-PASS gates are excluded without copying their records or outputs.

The builder copies only per-clip reconstruction, detection, and tracking outputs for eligible records. It does not copy raw video or simulator episode rows. Source video SHA-256 values are calculated only when a clip is eligible and a source video exists.
