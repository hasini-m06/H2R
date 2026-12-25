# Coordinate frames and commissioning

All robot and table positions in the backend are millimetres. Angular joints are degrees. Phone camera intrinsics are pixels; ARKit transforms use metres and must be converted once at the gateway boundary. Define `T_A_B` as the transform mapping coordinates expressed in frame B into frame A. Establish table frame `T`, robot base frame `B`, and camera frame `C`; use the measured `T_B_T` and image-to-table homography. Never infer the robot's link geometry from a base marker.

## Robot measurements
1. With servo power disconnected, identify each physical joint and gripper role.
2. Measure link pivot-to-pivot lengths and record axes and mechanical limits.
3. Assign unique PCA9685 channels only after wiring inspection.
4. For each servo, test pulse endpoints at low power with the linkage unloaded; stop before binding. Record direction, neutral, safe range, and offsets individually.
5. Check supply polarity and voltage before attaching servos. Validate supply and wiring under representative load. Use an external fused supply and a physical power disconnect.
6. Save calibration, then test one joint at a time with low speed. Never auto-home.

## Camera/workspace
Mount four ArUco markers at measured table corners, enter their physical coordinates in millimetres, and solve a homography. Attach a separately identified marker rigidly to the robot base and measure/solve its transform to the table. Validate with several known points. Use table-plane mapping when depth is invalid; cube height must be measured. Reject uncertain or overlapping detections.

## Wiring
Pi 3.3 V to PCA9685 logic VCC; Pi SDA/SCL to SDA/SCL; common ground. External 5 V supply positive to PCA9685 servo V+ and negative to ground. Servo signal/positive/ground connect to configured outputs. Do not feed servo current from the Pi. Electrolytic capacitor polarity: positive to V+, negative stripe/lead to ground; verify polarity and voltage rating before power. A 1000 uF capacitor does not replace current-capable wiring, fuse, or supply validation.

Native iOS build/signing requires Xcode on macOS. The current phone source is a gateway prototype; its WebSocket endpoint selection, depth/confidence payload, and laptop receiver are not implemented, and no iPhone stream has been hardware-tested.
