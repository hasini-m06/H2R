"""mjlab-format CSV -> NPZ for SuperMimic, without mjlab's W&B upload.

Callers: finale/retarget/soma_stage.py, run in the SuperMimic env (~/Projects/_external/supermimic/.venv).
Reuses mjlab's MotionLoader (interpolation to 50 fps, velocities). mjlab's own main() hardcodes /tmp and uploads.
"""
import sys
from pathlib import Path

import numpy as np

JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def convert(csv_path: Path, out: Path, input_fps: float = 30.0, output_fps: float = 50.0, device: str = "cuda:0") -> int:
    from mjlab.scripts.csv_to_npz import MotionLoader
    m = MotionLoader(motion_file=str(csv_path), joint_names=JOINTS, input_fps=input_fps,
                     output_fps=output_fps, line_range=None, device=device)
    np.savez(out, fps=[output_fps], joint_names=np.array(m.joint_names), joint_pos=m.motion_dof_poss.cpu().numpy(),
             joint_vel=m.motion_dof_vels.cpu().numpy(), root_pos_w=m.motion_base_poss.cpu().numpy(),
             root_quat_w=m.motion_base_rots.cpu().numpy(), root_lin_vel_w=m.motion_base_lin_vels.cpu().numpy(),
             root_ang_vel_w=m.motion_base_ang_vels.cpu().numpy())
    return int(m.motion_dof_poss.shape[0])


if __name__ == "__main__":
    print(convert(Path(sys.argv[1]), Path(sys.argv[2])), "frames at 50 fps")
