from dataclasses import dataclass
from typing import Literal
import math

@dataclass(frozen=True)
class ArmGeometry:
    """Planar links measured in millimetres; None means geometry is uncommissioned."""
    upper_arm_mm: float | None = None
    forearm_mm: float | None = None
    wrist_mm: float | None = None

@dataclass(frozen=True)
class JointLimit:
    minimum_deg: float
    maximum_deg: float

class UnreachableTarget(ValueError):
    pass

def inverse_kinematics(x_mm: float, y_mm: float, z_mm: float, tool_pitch_deg: float,
                       geometry: ArmGeometry, limits: tuple[JointLimit, ...]) -> tuple[float, ...]:
    """Analytic base + planar shoulder/elbow/wrist IK. Never clamps failed targets."""
    links = (geometry.upper_arm_mm, geometry.forearm_mm, geometry.wrist_mm)
    if any(v is None or not math.isfinite(v) or v <= 0 for v in links):
        raise UnreachableTarget("robot link geometry is not calibrated")
    if len(limits) != 4:
        raise ValueError("four positioning joint limits are required")
    l1, l2, l3 = links
    base = math.degrees(math.atan2(y_mm, x_mm))
    radius = math.hypot(x_mm, y_mm)
    pitch = math.radians(tool_pitch_deg)
    wrist_r, wrist_z = radius-l3*math.cos(pitch), z_mm-l3*math.sin(pitch)
    c2 = (wrist_r*wrist_r+wrist_z*wrist_z-l1*l1-l2*l2)/(2*l1*l2)
    if not -1 <= c2 <= 1:
        raise UnreachableTarget("target is outside arm workspace")
    q2 = math.acos(c2)
    q1 = math.atan2(wrist_z, wrist_r)-math.atan2(l2*math.sin(q2), l1+l2*math.cos(q2))
    q3 = pitch-q1-q2
    solution = (base, math.degrees(q1), math.degrees(q2), math.degrees(q3))
    for angle, limit in zip(solution, limits):
        if not math.isfinite(angle) or not limit.minimum_deg <= angle <= limit.maximum_deg:
            raise UnreachableTarget("target solution violates calibrated joint limits")
    return solution

def forward_kinematics(joints_deg: tuple[float, float, float, float], geometry: ArmGeometry) -> tuple[float, float, float]:
    """Return end-effector XYZ in mm for (base, shoulder, elbow, wrist pitch)."""
    links=(geometry.upper_arm_mm,geometry.forearm_mm,geometry.wrist_mm)
    if any(v is None or not math.isfinite(v) or v<=0 for v in links):
        raise ValueError('robot link geometry is not calibrated')
    if len(joints_deg)!=4 or not all(math.isfinite(v) for v in joints_deg):
        raise ValueError('four finite positioning joint angles are required')
    l1,l2,l3=links
    base,q1,q2,q3=map(math.radians,joints_deg)
    pitch=q1+q2+q3
    radius=l1*math.cos(q1)+l2*math.cos(q1+q2)+l3*math.cos(pitch)
    z=l1*math.sin(q1)+l2*math.sin(q1+q2)+l3*math.sin(pitch)
    return radius*math.cos(base),radius*math.sin(base),z
