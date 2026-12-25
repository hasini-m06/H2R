# Acrylic arm commissioning checklist

**Do not enable the physical driver until every applicable item is checked.** The supplied component list does not establish which servo is mounted at which joint or the arm's geometry.

## Mechanical survey

1. Assemble the acrylic frame without powering the servos.
2. Photograph the arm from front, side and top.
3. Identify every independent axis and the gripper actuator.
4. Record which physical servo model is installed at each axis.
5. Measure base-to-shoulder height, upper-arm centre-to-centre length, forearm centre-to-centre length and wrist/tool offset in millimetres.
6. Record mechanical hard stops without driving a servo into them.
7. Identify collisions and the safe table/workspace region.

## Electrical survey

1. Confirm PCA9685 board logic VCC is connected to the Pi's 3.3V logic supply and SDA/SCL use the Pi I2C pins.
2. Confirm external 5V supply positive goes to PCA9685 V+ and negative to PCA9685 GND.
3. Confirm Pi ground and servo-supply ground are common.
4. Confirm servo connector polarity before inserting each lead.
5. Confirm capacitor polarity across the servo supply rail.
6. Keep the physical servo supply disconnected while checking wiring continuity.
7. Provide a physical, accessible servo-supply disconnect/emergency stop.

## Individual servo calibration

1. Test one servo at a time with the arm mechanically unloaded where possible.
2. Start with a conservative pulse width and low movement increments.
3. Determine direction, safe neutral, minimum and maximum without forcing the linkage.
4. Record pulse endpoints individually; do not assume MG996R, MG958 and MG90S share endpoints.
5. Assign PCA9685 channels only after tracing the physical wiring.
6. Save calibration and repeat a slow endpoint verification.

## Robot coordinate calibration

1. Define the robot-base origin and axis directions.
2. Measure all link lengths between joint axes, not acrylic outer edges.
3. Define joint zero directions and tool pitch convention.
4. Verify forward kinematics against manually measured poses.
5. Verify IK by sending target poses to the simulator only.
6. Use a calibration grid to measure end-effector positioning error.
7. Keep the initial physical workspace small and clear of people.

## Final safety gate

- [ ] Servo inventory and joint roles confirmed.
- [ ] PCA9685 channels traced.
- [ ] Servo endpoints and offsets measured.
- [ ] Link lengths and joint axes measured.
- [ ] Robot-base/table transform calibrated.
- [ ] Physical supply disconnect verified.
- [ ] Hardware watchdog and local limits tested.
- [ ] Low-speed single-joint tests passed.
- [ ] No automatic homing on startup.
- [ ] Operator has clear line of sight and access to power disconnect.

A software emergency-stop flag cannot guarantee power removal from a servo. Use a physical supply disconnect for commissioning.
