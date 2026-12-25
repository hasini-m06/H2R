# 2. Table fiducials for camera calibration

**Status:** accepted

**Context.** Human video has no metric depth and no camera pose. Retargeting needs table-frame positions in metres.

**Decision.** Four printed markers at known positions on the table give a homography, and with the camera intrinsics, the camera pose.
One larger anchor marker fixes identity. Unmarked video falls back to clicking four table corners.

**Consequences.** Metric scale and pose come from one frame with no extra hardware. Height above the table is still not observable from
one camera, so resting cubes use their known centre height and carried cubes use a prior; the quality gates reject clips where this fails.
