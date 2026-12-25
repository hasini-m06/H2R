from dataclasses import dataclass
import math

@dataclass(frozen=True)
class TrajectoryPoint:
    time_s: float
    positions: tuple[float,...]

def trapezoid(start: tuple[float,...], target: tuple[float,...], *, max_velocity: float, max_acceleration: float, hz: int=30) -> list[TrajectoryPoint]:
    if len(start)!=len(target) or not start: raise ValueError("pose dimensions must match and be nonempty")
    if max_velocity<=0 or max_acceleration<=0 or hz<=0: raise ValueError("limits and hz must be positive")
    distance=max(abs(b-a) for a,b in zip(start,target))
    if distance==0: return [TrajectoryPoint(0.0,start)]
    ramp=min(max_velocity/max_acceleration, math.sqrt(distance/max_acceleration))
    total=2*ramp+max(0.0,(distance-max_acceleration*ramp*ramp)/max_velocity)
    steps=max(1,math.ceil(total*hz)); points=[]
    for k in range(steps+1):
        t=min(total,k/hz)
        if t<ramp: travelled=.5*max_acceleration*t*t
        elif t<=total-ramp: travelled=.5*max_acceleration*ramp*ramp+max_velocity*(t-ramp)
        else: travelled=distance-.5*max_acceleration*(total-t)**2
        ratio=max(0,min(1,travelled/distance))
        points.append(TrajectoryPoint(t,tuple(a+(b-a)*ratio for a,b in zip(start,target))))
    return points
