# Questions judges may ask

Answers reflect 20 December 2026. Update them as results arrive.

**What problem do you solve?**
Human video is cheap to record but cannot train a robot directly. We turn it into robot-feasible training episodes and test whether that helps.

**What exactly comes from the human video?**
The task: cube start positions, target colour order and pick order. Timing is extracted but not used in training. Joint motion comes from inverse kinematics in the simulator. We do not relabel human wrist motion as robot joint actions.

**How big is the human-derived test set?**
Small: the held-out layouts come from only 2 clips, plus small position variations of them.

**Did the video change how the robot moves?**
No. Only the layout and pick order come from the video. The motion is scripted, and the model is not told the pick order.

**Then is it really learning from humans?**
It learns from layouts humans set up, with the motion scripted, not copied from their arms. The matched comparison against a scripted control tests whether that makes a difference. We have not measured it yet.

**Which model?**
NVIDIA GR00T N1.6 on a 16 GB card, with most of the network frozen. The SO-101 model trained the projector layers only. The G1 script first tries to also train the last 4 DiT blocks and falls back to projector only if that does not fit. Which one the G1 got: the last 4 DiT blocks fit (462 M trainable parameters).

**Why not train the whole model?**
It ran out of memory on 16 GB in our trials (`docs/evidence/g1_humanoid/training/`). We estimate a 40 GB or larger card is needed; we have not run it.

**Why LiDAR?**
It gives distance in metres, which separates cubes from flat paper targets of the same colour.

**Did you use fiducial markers?**
We saw none in the preview frames of our recordings. We use the table plane from depth.

**Does it work on any robot?**
The method and base model carry over. Each new robot needs its own configuration, demos and fine-tune. Onboarding a new arm (`docs/NEW_ARM.md`) is tested for data preparation only.

**Does it run on a real robot?**
No. There has been no real-robot run.

**What happens when the model makes a mistake?**
In the framework, an assist layer detects it and a script recovers, logging every intervention. It is tested only on a mock robot, is wired into the SO-101 loop, and available for the G1 with `--assist` (tested only on a fake sim, not used by the G1 pipeline), and the G1 test does not use it.

**What is your success rate?**
SO-101 arm in sim at step 5,000: 3/10 on familiar positions, 0/10 on wider positions, 0/10 outside them. G1, model alone: 0 of 90 cubes and 0 of 30 full sorts for both original models (video-derived and random-layout). A rescue model on both datasets placed 2 of 90 cubes, and a retrain with more data and carry-and-drop clips placed 1 of 90; neither made a full sort. With a scripted assist layer on 4 layouts: rescue model 1 of 4 full sorts, retrained model 0 of 4 (reported as assisted, not learned). In the videos the robot reaches and picks up cubes but never drops one into a bin.

**What failed?**
See the failures table in `docs/JOURNEY.md`.

**Is this new?**
No. HOP, OKAMI, MimicGen and NVIDIA's video-to-data work are prior art. Our question is whether quality-gated human-derived targets beat an equal scripted planner.

**What did AI tools do?**
We used Claude Code agents to write and test code. Check the event rules and be ready to explain every part yourselves.

**How can we reproduce it?**
Pinned versions are in `versions.toml`. Tests: `python -m pytest framework isaac tools` (118 passed, 6 skipped on our machine). The G1 chain is `isaac/groot/g1_pipeline.sh`, which needs the GPU, Isaac Sim, GR00T and our video-derived layouts.
