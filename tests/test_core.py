import time
import pytest
from h2r.robot.model import ArmGeometry, JointLimit, inverse_kinematics, UnreachableTarget
from h2r.robot.safety import SafetyState
from h2r.teleop.mapping import ClutchMapper, LowPass
from h2r.vision.workspace import WorkspaceMap
from h2r.hardware.driver import HardwareAgent
from h2r.robot.calibration import ServoCalibration
from h2r.robot.trajectory import trapezoid
from h2r.vision.depth import depth_pixel_to_camera, transform_point
from h2r.sorting.planner import SortPlan

def test_ik_requires_geometry():
    with pytest.raises(UnreachableTarget): inverse_kinematics(100,0,100,0,ArmGeometry(),tuple(JointLimit(-180,180) for _ in range(4)))

def test_clutch_reanchors():
    m=ClutchMapper(); assert m.update((0,0,0),(10,20,30),False)==(10,20,30)
    assert m.update((1,0,0),(10,20,30),False)[0] == 130
    assert m.update((2,0,0),(10,20,30),True)==(10,20,30)
    assert m.update((4,0,0),(11,21,31),False)==(11,21,31)

def test_filter_and_workspace_map():
    assert LowPass(.5).update((4,2))==(4,2)
    m=WorkspaceMap([[0,0],[100,0],[100,100],[0,100]],[[0,0],[200,0],[200,100],[0,100]])
    assert m.pixel_to_mm(50,50)==pytest.approx((100,50),abs=.1)

def test_safety_rejects_disabled_and_stale():
    s=SafetyState(); now=time.time()
    assert not s.accept_target(enabled=False,estopped=False,timestamp=now,now=now)
    assert not s.accept_target(enabled=True,estopped=False,timestamp=now-1,now=now)
    assert s.accept_target(enabled=True,estopped=False,timestamp=now,now=now)

def test_hardware_never_enables_by_default():
    assert not HardwareAgent().enable(device_detected=True,physical_estop_confirmed=True)

def test_servo_conversion_rejects_out_of_range():
    c=ServoCalibration(0,0,180,500,2500)
    assert c.pulse_us(90)==pytest.approx(1500)
    with pytest.raises(ValueError): c.pulse_us(181)

def test_simulation_uses_shared_ik_and_rejects_unreachable_target():
    from h2r.robot.simulation import SimulatedArm
    from h2r.robot.model import UnreachableTarget
    sim=SimulatedArm();move=sim.move_cartesian((160,20,105))
    assert len(move.joint_angles_deg)==4 and move.trajectory_points>1
    assert move.end_effector_mm==pytest.approx((160,20,105),abs=1e-5)
    with pytest.raises(UnreachableTarget): sim.move_cartesian((1000,0,100))

def test_watchdog_sequence_and_slew():
    c=ServoCalibration(0,-90,90,500,2500)
    agent=HardwareAgent((c,),hardware_mode=True,slew_deg_s=20)
    assert agent.enable(device_detected=True,calibration_complete=True,operator_enabled=True,physical_estop_confirmed=True)
    now=time.time()
    from h2r.hardware.driver import CommandEnvelope
    assert agent.accept(CommandEnvelope(1,now,(90,)),now=now)
    assert agent.last_positions[0] == pytest.approx(10)
    assert not agent.accept(CommandEnvelope(1,now,(0,)),now=now)
    assert not agent.accept(CommandEnvelope(2,now-2,(0,)),now=now)

def test_trajectory_and_depth():
    points=trapezoid((0.,),(10.,),max_velocity=4,max_acceleration=8,hz=50)
    assert points[0].positions==(0.,) and points[-1].positions==(10.,)
    assert depth_pixel_to_camera(10,20,2,(100,100,10,20))==(0.,0.,2.)
    assert depth_pixel_to_camera(10,20,2,(100,100,10,20),confidence=0) is None
    assert transform_point((1,2,3),[[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]])==(2.,2.,3.)

def test_sort_plan_preview_gates():
    plan=SortPlan()
    preview=plan.prepare({"confidence":.95},"red-bin",True,True,True,True)
    assert preview["sequence"][0]=="APPROACH"
    with pytest.raises(ValueError): SortPlan().prepare({"confidence":.1},"red-bin",True,True,True,True)
