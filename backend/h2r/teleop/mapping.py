from dataclasses import dataclass
import math

@dataclass(frozen=True)
class HandSample:
    wrist: tuple[float, float, float]
    thumb_tip: tuple[float, float, float]
    index_tip: tuple[float, float, float]
    handedness: str
    confidence: float

def pinch_distance(sample: HandSample) -> float:
    return math.dist(sample.thumb_tip, sample.index_tip)

def finger_curl(tip: tuple[float,float,float], pip: tuple[float,float,float], wrist: tuple[float,float,float]) -> float:
    """Normalized tip-to-wrist / PIP-to-wrist ratio; heuristic, not anatomical angle."""
    denom = math.dist(pip, wrist)
    return 0.0 if denom < 1e-9 else max(0.0, min(1.0, 1-math.dist(tip,wrist)/denom))

class ClutchMapper:
    def __init__(self, gain: tuple[float,float,float] = (120, -120, 100)):
        self.gain = gain
        self.anchor = None
        self.robot_anchor = None
        self.held = True

    def hold(self):
        """Forget the hand anchor so the next open-hand sample cannot jump."""
        self.held = True
        self.anchor = None
        self.robot_anchor = None

    def update(self, hand_xyz, robot_xyz, clutch: bool):
        if clutch or hand_xyz is None:
            self.held = True
            return robot_xyz
        if self.held or self.anchor is None:
            self.anchor, self.robot_anchor, self.held = hand_xyz, robot_xyz, False
            return robot_xyz
        return tuple(self.robot_anchor[i] + (hand_xyz[i]-self.anchor[i])*self.gain[i] for i in range(3))

class LowPass:
    def __init__(self, alpha: float = .25):
        if not 0 < alpha <= 1: raise ValueError("alpha must be in (0,1]")
        self.alpha, self.value = alpha, None
    def update(self, values):
        if self.value is None: self.value = tuple(values)
        else: self.value = tuple(a+self.alpha*(b-a) for a,b in zip(self.value,values))
        return self.value

    def reset(self):
        self.value = None
