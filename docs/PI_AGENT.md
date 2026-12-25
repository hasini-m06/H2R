# Raspberry Pi agent communication

Start the FastAPI laptop backend on the LAN interface: `uvicorn h2r.api.app:app --host 0.0.0.0 --port 8000`. On the Pi, install the H2R Python package and run `python -m h2r.hardware.agent_client --url ws://LAPTOP_IP:8000/ws/agent`.

The Pi client currently sends only protocol hello and simulated status heartbeats. The laptop explicitly replies that hardware commands are disabled and accepts no actuator commands. This validates local network connectivity and dashboard status without energizing servos. There is no physical Pi hardware command channel in this stage.
