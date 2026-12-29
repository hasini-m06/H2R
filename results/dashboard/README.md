# G1 sorting results for the dashboard

These compact summaries come from the existing per-episode records in `isaac/stats.csv`. Only completed records for the sorting task are eligible; stacking runs are a different task. The page displays the 30 highest ranked of 32 eligible episodes and does not load rendered rollouts or copy source artifacts.

## Provenance and limits

Every episode is from a hand-written scripted G1 simulation, not a trained policy or GR00T. The early-sort script attribution is marked as inferred in the source documentation; video-sort records name `sim/record_front.py`. Episode ID is the run name plus seed because the source has no separate episode identifier. The CSV records do not provide layout IDs, drops, falls, or retries. Those values remain unavailable; `attempts` is not treated as retries. Completion time is available only for video-sort episodes and is simulated time.

The CSV's `source_file` paths identify historical JSON exports, but those files are not present in this checkout. Each dashboard item points back to its `isaac/stats.csv` row and retains that historical reference as unavailable rather than implying the JSON was verified.

## Ranking

Episodes are ordered by correctly sorted cubes descending, full-sort status descending, then drops, falls, retries and completion time ascending when recorded. Missing measurements sort after measured values at their criterion. Run name and seed break remaining ties. Duplicate run/seed entries and non-sort tasks are excluded. No evaluation was rerun and no output was fabricated.
