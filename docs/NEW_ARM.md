# Onboarding an unknown robot arm

All times below are **estimates**, not measurements on a new arm.

**Status:** data preparation and loader validation are tested on CPU. Training, serving and driving a new arm
have **not** been run through this path. No physical arm has been driven by this project.

## 0. Fast route: scripted colour pick-and-place, no training

Fixed camera, flat table, coloured cubes onto same-coloured paper targets. Needs no dataset or GPU. Tested on
synthetic images, recorded top-down frames and a mock arm only: **no physical arm or live camera yet**.

1. **Driver.** Subclass `CartesianArm` (`framework/pickplace.py`): `move_to(x, y, z)`, `open()`, `close()`, `home()`,
   metres in the arm's base frame, tool down, calls block until done. `move_to` gets waypoints a few mm apart;
   `home()` must itself be slow (the speed limit cannot cover it) and end clear of the camera's view.
2. **Config.** `cp framework/tasks/pickplace_knowledge.json my_arm.json`, then measure `table_z_m` (tool z touching
   the table), `home_xyz_m` (where `home()` ends), `workspace_m` (`{"min": [x,y,z], "max": [x,y,z]}`, the allowed
   tool positions), `cube_height_m` and `camera_height_m` (lens above table; `null` skips the perspective
   correction, which can cost 1-2 cm near the image edges). Keep `max_speed_mps` low at first.
3. **Calibrate.** Put 4 marks at the corners of the work area and a 5th near the middle. Touch each with the tool tip
   and note x,y. Then click them in the same order:
   ```bash
   python -m framework.perception.tabletop --camera webcam --size 640x480 --knowledge my_arm.json \
       --points "x1,y1 x2,y2 x3,y3 x4,y4 x5,y5" --out calib.json
   ```
   The 5th point is predicted from the other four and must be within 8 mm, else nothing is saved. Without a window:
   add `--save-frame frame.png`, read the pixel positions, rerun with `--pixels "u,v ..."`.
   Recalibrate whenever the camera, table or arm base moves: this is **not** detected.
4. **Dry run** (default, the arm is not even connected). Arm out of view, then check every printed position with a ruler:
   ```bash
   python -m framework.pickplace --knowledge my_arm.json --calib calib.json
   ```
   A colour that is missed or confused: tune `hsv` (OpenCV `[h_lo, h_hi, s_min, v_min]`), and `cube_area_m2` /
   `target_area_m2`, which tell a cube from the paper of the same colour.
5. **Live**, with a person on the e-stop:
   ```bash
   python -m framework.pickplace --knowledge my_arm.json --calib calib.json --driver my_driver:MyArm --live
   ```
   Any key stops between waypoints and leaves the arm where it is (gripper unchanged). It is not an e-stop.

### Record training data from it (off by default)

```bash
pip install pyarrow   # where pickplace runs (offline: use the gr00t env, which has it); ffmpeg must be on PATH
python -m framework.pickplace --knowledge my_arm.json --calib calib.json --driver my_driver:MyArm --live \
    --record ~/myarm_data
conda activate gr00t
python isaac/groot/new_arm.py ~/myarm_data ~/myarm_out --name myarm    # CPU check, writes finetune.sh
```

One episode per cube, 10 fps, LeRobot v2.1, one camera (`front`), task "put the <colour> cube on the <colour> target".
State and action are `[x, y, z, gripper]` (metres, base frame; gripper 1 open, 0 closed). An episode is written only
if the camera sees the cube within `placed_within_m` of its target, or else you press `y`. A cube on paper of its own
colour often merges with it, so expect to be asked. Put the cubes back and rerun to add episodes to the same folder,
then rerun `new_arm.py` into a **new** output folder.

`new_arm.py` marks xyz RELATIVE without `--absolute`. That is intended: the columns are positions with no rotation, so
action minus state is a plain displacement.

- **State is not measured** unless the driver also has `read_xyz() -> (x, y, z)` (quick, non-blocking). Without it the
  state is the previous command, a policy may learn to copy it, and `info.json` says so. Add `read_xyz` if the SDK can.
- The gripper value is always the command; no joint angles are recorded.
- Episodes recorded slower than about 8 fps are discarded (`move_to` or `read_xyz` taking over 20 ms).
- The arm's `home()` motion is not recorded. Driving the arm with the trained policy needs a cartesian adapter
  (section 5): `apply_action` gets `[x, y, z, gripper]` at 10 Hz. That adapter is **not written**.
- **Not tried** on a physical arm or live camera, and no policy has been trained on this data. How many episodes are
  enough is unknown.

Limits of the scripted route: one cube per colour; no check that a grasp succeeded (except when recording); gripper yaw is not aligned to the cube.

Sections 1-6 below are the **learned-policy** route.

## 1. Ask the organisers (before touching anything)

Data
- Is there a recorded dataset? Which LeRobot version and `codebase_version` (v2.1 or v3.0)? Can they export v2.1?
- How many episodes, and of which task? What is the task sentence? (For scale: our SO-101 training split has 150 episodes.)
- Is `action` the commanded absolute joint position? Or velocity, delta, torque or end-effector pose?
- Joint order and names. Units: radians, degrees, or LeRobot's -100..100 (`use_degrees`)? Gripper range, and which end is open?
- Calibration files for this exact arm. Were they used to record the data?
- fps. Camera names, count, resolution, codec, mounting. Will the cameras be in the same place when we run?

Hardware
- Arm model, SDK or driver (Python?), connection (USB, CAN, Ethernet), control rate.
- Is there a physical e-stop? Who holds it? What does torque-off do: does the arm fall?
- Joint position, velocity and torque limits. Are they enforced by firmware or only by our code?
- Home pose and workspace keep-out zones. Can we move it by hand when unpowered?
- Do we run our own computer? Which GPU? How much arm time do we get, and when?

## 2. Prepare and validate (est. 5 min for a small dataset, CPU only)

```bash
conda activate gr00t
python isaac/groot/new_arm.py /path/to/dataset /path/to/out --name myarm
```

The dataset is only read. `out/` gets `dataset/` (symlinked data and videos, plus generated `modality.json` and
statistics), `arm_myarm_config.py` and `finetune.sh`. It ends with `LOAD OK` and the serve command.

Read the printout, do not just look for `LOAD OK`:
- **Groups.** The gripper is found by a name containing `grip` or `jaw`. Otherwise pass `--gripper 5` (bimanual: `5,11`).
- **Representation.** Arm joints are RELATIVE and the gripper ABSOLUTE. If `action` is not joint positions, pass `--absolute`.
  Velocity, torque or end-effector actions load, but nothing here drives them correctly without adapter work.
- **Units.** If not declared in `info.json`, the script only guesses. GR00T learns whatever the numbers are; the
  adapter must send the same unit back.
- Options change the output, so rerun into a **new** `out` folder.

**v3.0 datasets** (what current LeRobot records) are converted automatically to v2.1 in `out/converted/`, with
NVIDIA's `Isaac-GR00T/scripts/lerobot_conversion/convert_v3_to_v2.py`. The source is only read. `out/` then holds a
second copy of the data, and `out/dataset` points into it. Every converted video's frame count is checked against
its episode length, and a mismatch stops the run. Tested on CPU up to `LOAD OK` with the public
`lerobot/svla_so101_pickplace` (50 episodes, two AV1 cameras); nothing was trained on it.

The converter needs its own environment. Build it **before** the event (needs network; do not install into `gr00t`):

```bash
ENV=~/robotics/envs/lerobot_conversion          # LEROBOT_PYTHON=$ENV/bin/python if elsewhere
uv venv --python 3.10 $ENV
GIT_LFS_SKIP_SMUDGE=1 uv pip install --python $ENV/bin/python --torch-backend cpu \
  huggingface_hub jsonlines numpy pyarrow tqdm \
  "lerobot @ git+https://github.com/huggingface/lerobot.git@c75455a6de5c818fa1bb69fb2d92423e86c70475"
```

Other limits: state and action up to 128 numbers each, episodes of at least 16 frames, cameras stored as video.

## 3. Fine-tune (est. 3 h for 5000 steps at batch 4 x 8 accumulation, 16 GB card)

The GPU must be free.

```bash
/path/to/out/finetune.sh               # STEPS=2000 for a shorter first run
```

Running `new_arm.py ... --train` does steps 2 and 3 in one go. The base model is `~/robotics/models/GR00T-N1.6-3B`
(`BASE_MODEL` overrides). Memory use depends on camera count and was only tried with two 640x480 cameras.

The dataset's statistics replace the checkpoint's (`GROOT_OVERRIDE_STATS=1`). Check after the first checkpoint:
`new_embodiment` min/max in `out/ckpt/checkpoint-*/statistics.json` must match `out/dataset/meta/stats.json`.

## 4. Serve and check without the arm (est. 15 min)

Run the serve command that `new_arm.py` printed (change the step number if you trained fewer than 5000).
It listens on 127.0.0.1:5555 with no authentication.

Then compare predictions with recorded actions before any hardware (GPU, in the Isaac-GR00T folder):

```bash
python gr00t/eval/open_loop_eval.py --dataset-path /path/to/out/dataset --embodiment-tag NEW_EMBODIMENT \
  --model-path /path/to/out/ckpt/checkpoint-5000 --traj-ids 0 --action-horizon 16 --modality-keys single_arm gripper
```

Use the group names from step 2. A good open-loop plot does not show that the task will succeed.

## 5. Write the adapters (est. 2 to 4 h with a working Python SDK; much more without)

**Robot.** Subclass `RobotAdapter` (`framework/robots/base.py`) and register it with `@register_robot("myarm")`:

| Member | On hardware |
| --- | --- |
| `name`, `spec` | `EmbodimentSpec`: state and action dims, `action_hz` = dataset fps, `CameraSpec` per camera, slices as in `modality.json` |
| `reset(seed)` | `LiveController.run` calls this first. Move slowly to the dataset's start pose, or do nothing |
| `read_state()` | Measured joints, float32, same order and unit as `observation.state` |
| `read_cameras()` | `{name: (H, W, 3) uint8 RGB}`, same names and sizes as training. OpenCV gives BGR: convert |
| `apply_action(row)` | One absolute target per control step. All safety checks live here |
| `read_object_positions()` | Optional. Without it, do not use `stop_on_success` |

Convert units inside the adapter, as `framework/robots/so101.py` does.

**Policy.** A new arm also needs a `PolicyAdapter`. `framework/models/groot_so101.py` hardcodes 6 joints and the
cameras `front` and `wrist`: copy it and change the camera names, dims and group keys. For an SO-101-like arm in
degrees **with cameras exactly `front` and `wrist` at 640x480** it can be used as is with `units="deg"` and `dataset=out/dataset`, after adding `"units": "deg"` to that
copy's `meta/info.json` (only once confirmed). LeRobot's -100..100 mode is not supported by `so101_units.py`.

**Task.** `LiveController` also needs a `TaskSpec` whose instruction is the dataset's task sentence.

## 6. Safety checks before the first powered motion

On this route the framework does **no** clipping, rate limiting or watchdog. The adapter must.

- [ ] E-stop or power cut tested, and one person holds it for the whole session. Know whether the arm falls.
- [ ] `apply_action` rejects NaN and wrong shape, clips to joint limits, and limits the change per step
      (start at a few degrees).
- [ ] Units and sign checked **per joint**: read the state while moving each joint by hand; then command one
      joint at a time by a small amount.
- [ ] Gripper direction checked.
- [ ] Live state lies inside the dataset's min/max (`out/dataset/meta/stats.json`).
- [ ] Dry run: run the policy on live cameras and state, **print** actions, send nothing. First target must be close
      to the current pose.
- [ ] Cameras match training views and names are not swapped.
- [ ] A stop or crash leaves the arm holding or safely torque-off. `LiveController` only catches Ctrl-C.
- [ ] First motion at reduced speed, clear workspace, nobody within reach.
