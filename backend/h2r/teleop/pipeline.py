"""Validated landmark-to-Cartesian teleoperation pipeline (no hardware side effects)."""
from dataclasses import dataclass
from math import isfinite
from typing import Sequence
from h2r.teleop.mapping import ClutchMapper, LowPass

@dataclass(frozen=True)
class TeleopObservation:
    wrist: tuple[float, float, float]
    confidence: float
    clutch: bool
    gripper_closed: bool = False
    timestamp: float = 0.0

class TeleopPipeline:
    def __init__(self, gain=(120.0, -120.0, 100.0), smoothing=0.28,
                 workspace=((0.0, 300.0), (-180.0, 180.0), (0.0, 250.0)), min_confidence=0.55):
        self.mapper=ClutchMapper(gain)
        self.filter=LowPass(smoothing)
        self.workspace=workspace
        self.min_confidence=min_confidence
        self.last_target=None
        self.last_timestamp=0.0

    def hold(self):
        self.mapper.hold()
        self.filter.reset()
        self.last_target=None

    def update(self, observation: TeleopObservation, current_target: Sequence[float]):
        vals=(*observation.wrist, observation.confidence, observation.timestamp, *current_target)
        if len(observation.wrist)!=3 or len(current_target)!=3 or not all(isfinite(float(v)) for v in vals):
            raise ValueError('invalid teleoperation observation')
        if observation.timestamp<=self.last_timestamp:
            raise ValueError('observation timestamp must increase')
        self.last_timestamp=observation.timestamp
        if observation.confidence < self.min_confidence:
            self.mapper.update(None,current_target,True)
            self.last_target=tuple(current_target)
            return {'accepted':False,'reason':'low_confidence','target_mm':self.last_target,'gripper_closed':False}
        raw=self.mapper.update(observation.wrist,current_target,observation.clutch)
        filtered=self.filter.update(raw)
        target=tuple(max(lo,min(hi,float(v))) for v,(lo,hi) in zip(filtered,self.workspace))
        self.last_target=target
        return {'accepted':True,'reason':'clutched' if observation.clutch else 'tracking','target_mm':target,'gripper_closed':bool(observation.gripper_closed)}
