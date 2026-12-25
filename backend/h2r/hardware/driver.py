"""Hardware boundary. Real PCA9685 is opt-in and requires per-joint calibrations."""
from dataclasses import dataclass
import time
from h2r.robot.calibration import ServoCalibration

class FakePCA9685:
    def __init__(self): self.commands={}; self.connected=True
    def set_duty(self, channel: int, duty: int):
        if not 0<=channel<=15 or not 0<=duty<=65535: raise ValueError("invalid PCA9685 output")
        self.commands[channel]=duty

class RealPCA9685:
    def __init__(self, frequency_hz: float):
        try:
            import board
            from adafruit_pca9685 import PCA9685
        except ImportError as exc: raise RuntimeError("PCA9685 driver dependencies are unavailable; install the hardware extra on Raspberry Pi") from exc
        self.i2c=board.I2C(); self.device=PCA9685(self.i2c); self.device.frequency=round(frequency_hz)
    def set_duty(self, channel: int, duty: int): self.device.channels[channel].duty_cycle=duty
    def close(self): self.device.deinit(); self.i2c.deinit()

@dataclass
class CommandEnvelope:
    sequence: int
    timestamp: float
    positions_deg: tuple[float,...]

class HardwareAgent:
    def __init__(self, calibrations: tuple[ServoCalibration,...]=(), driver=None, hardware_mode=False, watchdog_s=.5, slew_deg_s=20):
        self.calibrations=calibrations; self.driver=driver or FakePCA9685(); self.hardware_mode=hardware_mode
        self.watchdog_s=watchdog_s; self.slew_deg_s=slew_deg_s; self.enabled=False; self.estopped=False
        self.last_sequence=-1; self.last_timestamp=0.0; self.last_positions=[(c.min_deg+c.max_deg)/2 for c in calibrations]; self.last_receive=0.0
    def enable(self, *, device_detected=False, calibration_complete=False, operator_enabled=False, physical_estop_confirmed=False):
        self.enabled=bool(self.hardware_mode and device_detected and calibration_complete and operator_enabled and physical_estop_confirmed and not self.estopped)
        return self.enabled
    def stop(self): self.enabled=False; self.estopped=True
    def accept(self, command: CommandEnvelope, *, now=None):
        current=time.time() if now is None else now
        if not self.enabled or self.estopped: return False
        if command.sequence<=self.last_sequence or command.timestamp<=self.last_timestamp or command.timestamp>current+.1 or current-command.timestamp>self.watchdog_s: return False
        if len(command.positions_deg)!=len(self.calibrations): return False
        dt=max(.001,current-self.last_receive) if self.last_receive else self.watchdog_s
        # Validate the complete vector before the first output write. This prevents
        # partial actuator updates when a later joint has an invalid command.
        try:
            for target,cal in zip(command.positions_deg,self.calibrations): cal.duty_cycle(target)
        except ValueError:
            return False
        next_positions=[]
        for old,target,cal in zip(self.last_positions,command.positions_deg,self.calibrations):
            delta=max(-self.slew_deg_s*dt,min(self.slew_deg_s*dt,target-old))
            next_positions.append(old+delta)
        for cal,position in zip(self.calibrations,next_positions): self.driver.set_duty(cal.channel,cal.duty_cycle(position))
        self.last_positions=next_positions; self.last_sequence=command.sequence; self.last_timestamp=command.timestamp; self.last_receive=current
        return True
