# 4. Isaac Lab's Pink IK for arm control in Isaac Sim

**Status:** accepted, Linux only

**Context.** The Isaac policy and the scripted expert output wrist poses plus hand joints (38-D). Something has to turn wrist poses into
joint commands inside the simulator.

**Decision.** Use Isaac Lab's Pink task-space action, as in its G1 Inspire pick-and-place environment.

**Consequences.** Pink needs Pinocchio, which has no Windows wheel, so the Isaac part runs on Linux only. A conda-forge route for Windows
is described in `isaac/README.md` but is unverified.
