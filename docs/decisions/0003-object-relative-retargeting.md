# 3. Retarget task goals, never copy wrist motion into joints

**Status:** accepted

**Context.** The brief: "Directly relabeling human wrist motion as humanoid joint actions is not a valid conversion." Human and
robot arms differ in length, joint limits and hand shape.

**Decision.** Extract what the human did (which cube, which bin, phase timing, approximate path), turn it into object-relative pick and
place targets, and solve them with the robot's own IK under its limits. The IK residual is a quality gate.

**Consequences.** Supervision is always feasible for the G1. What carries over from the human is task structure (order, timing, path shape),
which is what the post-training ablation has to measure.
