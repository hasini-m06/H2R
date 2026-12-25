"""Deterministic simulation-only arm using shared IK/FK and trajectory code.

Dimensions and limits are illustrative software-test values only. They are not
measurements or defaults for the physical acrylic arm.
"""
from dataclasses import dataclass
from h2r.robot.model import ArmGeometry, JointLimit, inverse_kinematics, forward_kinematics, UnreachableTarget
from h2r.robot.trajectory import trapezoid

@dataclass(frozen=True)
class SimulationMove:
    joint_angles_deg: tuple[float,...]
    end_effector_mm: tuple[float,float,float]
    trajectory_points: int

class SimulatedArm:
    def __init__(self):
        self.geometry=ArmGeometry(100.0,100.0,60.0)
        self.limits=tuple(JointLimit(-150.0,150.0) for _ in range(4))
        self.joints=inverse_kinematics(150.0,0.0,100.0,0.0,self.geometry,self.limits)
    def move_cartesian(self, xyz_mm: tuple[float,float,float]) -> SimulationMove:
        if len(xyz_mm)!=3: raise ValueError('simulation target must have XYZ millimetres')
        target=inverse_kinematics(*xyz_mm,0.0,self.geometry,self.limits)
        points=trapezoid(self.joints,target,max_velocity=30.0,max_acceleration=60.0,hz=30)
        self.joints=target
        return SimulationMove(target,forward_kinematics(target,self.geometry),len(points))
