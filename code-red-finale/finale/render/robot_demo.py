"""Play the G1 retarget motion in MuJoCo and write a video that follows the robot.

Callers: finale/pipeline.py (demo step), run with the SuperMimic venv (it has mujoco and imageio).
Usage: python -I robot_demo.py MOTION.csv REPORT.json URDF OUT.mp4
Reads: motion.csv (base xyz, base quaternion xyzw, 29 joint angles in rad, one row per frame),
       report.json (the joint names, in the same order as the CSV's joint columns, and fps).
The URDF's mesh paths must resolve; the caller passes a copy whose paths work.
"""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


def main(motion: Path, report: Path, urdf: Path, out: Path, size=(480, 640)) -> dict:
    A = np.loadtxt(motion, delimiter=",")
    rep = json.loads(report.read_text())
    joint_names, fps = rep["joints"], float(rep.get("fps", 30.0))
    # MuJoCo resolves mesh paths itself: write a copy beside the output with the paths made relative
    # to a meshes/ folder linked there.
    work = out.parent
    mesh_dir = work / "meshes"
    if not mesh_dir.exists():
        mesh_dir.symlink_to(Path(urdf).parent / "meshes")
    local = work / "g1_mujoco.urdf"
    local.write_text(Path(urdf).read_text().replace('filename="meshes/', 'filename="'))
    # The URDF's root is fixed; give the pelvis a free joint so the CSV's base can move the robot.
    spec = mujoco.MjSpec.from_file(str(local))
    spec.worldbody.bodies[0].add_freejoint()
    # A floor and a light, so the feet on the ground (or sinking into it, or sliding) can be seen.
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1],
                            rgba=[0.55, 0.58, 0.62, 1.0])
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.9, 0.9, 0.9])
    m = spec.compile()
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, *size)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance, cam.azimuth, cam.elevation = 2.4, 120, -10
    adr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names}
    writer = imageio.get_writer(str(out), fps=fps, macro_block_size=1)
    for t in range(len(A)):
        d.qpos[:3] = A[t, :3]
        qx, qy, qz, qw = A[t, 3:7]  # the CSV stores xyzw; MuJoCo uses wxyz
        d.qpos[3:7] = [qw, qx, qy, qz]
        for i, n in enumerate(joint_names):
            d.qpos[adr[n]] = A[t, 7 + i]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam)
        writer.append_data(r.render())
    writer.close()
    return {"frames": int(len(A)), "fps": fps, "joints": len(joint_names)}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))))
