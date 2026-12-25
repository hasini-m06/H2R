from dataclasses import dataclass
import time

@dataclass
class SafetyState:
    enabled: bool = False
    estopped: bool = False
    last_command_time: float = 0.0

    def accept_target(self, *, enabled: bool, estopped: bool, timestamp: float, now: float | None = None) -> bool:
        current = time.time() if now is None else now
        if estopped or not enabled or timestamp > current + 0.1 or current-timestamp > 0.5:
            return False
        if timestamp <= self.last_command_time:
            return False
        self.last_command_time = timestamp
        return True
