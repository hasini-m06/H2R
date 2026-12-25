# 1. Unitree G1 with Inspire hands as the robot

**Status:** accepted

**Context.** PS-02 asks for a humanoid post-trained from GR00T N1.5/N1.6. GR00T is a policy, not a robot, so we had to pick a body.

**Decision.** Unitree G1 (29 DoF) with 5-finger Inspire hands. NVIDIA shows N1.6 on the G1, and Isaac Lab ships a G1 Inspire
pick-and-place environment (`G1_INSPIRE_FTP_CFG`). The Studio renders the same robot from Unitree's published URDF.

**Consequences.** Both halves of the project use one body. The fixed-base stance keeps scoring on manipulation; walking is out of scope.
