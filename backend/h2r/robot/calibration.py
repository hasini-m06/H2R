from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ServoCalibration:
    channel: int
    min_deg: float
    max_deg: float
    pulse_min_us: float
    pulse_max_us: float
    direction: int = 1
    offset_deg: float = 0.0
    frequency_hz: float = 50.0

    def pulse_us(self, angle_deg: float) -> float:
        if not 0<=self.channel<=15 or self.direction not in (-1,1): raise ValueError("invalid servo calibration")
        if not all(map(math.isfinite,(angle_deg,self.min_deg,self.max_deg,self.pulse_min_us,self.pulse_max_us,self.offset_deg))): raise ValueError("non-finite servo calibration")
        if self.min_deg>=self.max_deg or self.pulse_min_us<=0 or self.pulse_min_us>=self.pulse_max_us or self.frequency_hz<=0: raise ValueError("invalid calibration range")
        effective=self.offset_deg+self.direction*angle_deg
        if not self.min_deg<=effective<=self.max_deg: raise ValueError("joint command outside calibrated limits")
        return self.pulse_min_us+(effective-self.min_deg)/(self.max_deg-self.min_deg)*(self.pulse_max_us-self.pulse_min_us)

    def duty_cycle(self, angle_deg: float) -> int:
        return round(self.pulse_us(angle_deg)*self.frequency_hz/1_000_000*65535)
