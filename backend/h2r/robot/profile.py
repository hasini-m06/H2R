from pathlib import Path
from typing import Any
import yaml

def load_profile(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("actuator_count") != len(data.get("joints", [])):
        raise ValueError("profile actuator_count must match its joints")
    channels=[j.get("channel") for j in data["joints"] if j.get("channel") is not None]
    if len(channels) != len(set(channels)) or any(not isinstance(c,int) or not 0<=c<=15 for c in channels):
        raise ValueError("configured channels must be unique PCA9685 channels in [0,15]")
    for j in data["joints"]:
        lo,hi=j.get("min_deg"),j.get("max_deg")
        if lo is not None and hi is not None and lo>=hi: raise ValueError(f"invalid limits for {j['name']}")
    return data
