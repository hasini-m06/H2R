# H2R Phone Sensor — iOS app test package

A standalone SwiftUI + ARKit Xcode project for testing an iPhone as the H2R RGB and optional LiDAR sensor. It connects to a laptop over the local network and sends versioned `H2R1` binary WebSocket packets to `/ws/phone`.

**This ZIP contains the native iOS app source and a small mock receiver for connectivity testing. It is not a signed `.ipa` and cannot be installed by tapping the ZIP.** A Mac with Xcode is required to build and sign the app for an iPhone.

## What is included

- `PhoneSensor.xcodeproj` — openable Xcode project with a shared `PhoneSensor` scheme.
- `PhoneSensor/PhoneSensorApp.swift` — SwiftUI app, ARKit capture, camera preview, WebSocket client, bounded frame sender and depth serialization.
- `PhoneSensor/Info.plist` — camera and local-network usage descriptions plus local-network ATS configuration.
- `PhoneSensor/Assets.xcassets` — app icon.
- `TestBackend/` — lightweight H2R1 receiver for testing the iPhone app without installing the complete H2R backend.

## 1. Build the app in Xcode

1. Extract this ZIP on a Mac.
2. Open `PhoneSensor.xcodeproj` in Xcode.
3. Select the `PhoneSensor` scheme and the `PhoneSensor` target.
4. Open **Signing & Capabilities** and select your own Apple development Team. Xcode may ask you to sign in with an Apple Account.
5. If the bundle identifier is unavailable for your account, change `com.h2r.phonesensor` to a unique value in the target's **Signing & Capabilities** settings.
6. Connect and unlock a physical iPhone, trust the Mac if prompted, select the iPhone as the run destination, and press **Run**.
7. Accept the camera and local-network permission prompts.

Use a physical iPhone for meaningful testing. The app checks ARKit scene-depth support at runtime. On a device without LiDAR/scene-depth support, it should still send RGB frames and report `RGB only`.

## 2. Quick test with the included mock receiver

The mock receiver proves that the app can connect, complete the `H2R1` ready handshake, and transmit well-formed JPEG and optional depth packets. It does not run cube detection or robot logic.

On the Mac, open Terminal in this extracted folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r TestBackend/requirements.txt
python TestBackend/run_mock_server.py
```

The mock receiver listens on port `8000` on all network interfaces.

Find the Mac's Wi-Fi IPv4 address. On many Macs this command works:

```bash
ipconfig getifaddr en0
```

If it returns nothing, inspect the active Wi-Fi interface in **System Settings → Wi-Fi → Details** or run `ifconfig` and identify the active interface's `inet` address.

Keep the iPhone and Mac on the same Wi-Fi network. In H2R Phone Sensor, enter the Mac's IPv4 address and port `8000`, then tap **Connect and stream**. The app must receive the backend's `H2R1` ready message before starting ARKit capture. The Terminal window should print valid frame counts, RGB dimensions, depth dimensions (when available), tracking status and average frame rate.

If macOS asks whether Python may accept incoming network connections, allow it on the current private network. Do not expose this development receiver to the public internet.

## 3. Test with the actual H2R backend instead

Stop the mock receiver with `Ctrl+C`. Start the full H2R FastAPI backend from the H2R repository using its own setup instructions, binding it to `0.0.0.0` and port `8000`. In the iOS app, enter the H2R laptop's IPv4 address and connect to `/ws/phone`.

This app uses the H2R1 framing contract:

```text
H2R1 | uint32 big-endian metadata length | UTF-8 JSON metadata | JPEG bytes | optional depth bytes
```

The optional depth section contains row-major Float32 metres in little-endian order, followed by a row-major UInt8 confidence map when ARKit provides one. Metadata declares each section's dimensions and byte lengths.

The package's mock receiver validates these lengths. When testing against the latest H2R backend, use the matching `phone_protocol.py` and `/ws/phone` implementation from the same H2R revision; this app-only ZIP does not replace or update your backend.

## 4. What the app does and does not do

**Implemented in this app:**
- IPv4 and port validation.
- WebSocket connection and strict `H2R1` ready-handshake gate before camera capture.
- ARKit world-tracking camera capture and live local preview.
- Scene-depth capture when supported by the device.
- Camera intrinsics, camera transform and tracking-state metadata.
- Depth Float32 little-endian serialization and optional confidence-map serialization.
- Maximum 10 FPS send cadence and bounded buffering: one packet in flight plus only the newest pending AR frame.
- Explicit stop; camera/network stream is stopped when the app enters the background.
- Visible frame count, send-rate estimate, RGB size, tracking state and LiDAR capability.

**Not implemented by this sensor app:**
- Metric 3D cube reconstruction or size estimation.
- Table/workspace calibration or robot-base calibration.
- Cube segmentation, colour classification or object tracking.
- Servo commands, robot movement or autonomous sorting.

The app is a sensor gateway only. It has no physical motor command path.

## 5. What to send back after testing

Please record:
- iPhone model and iOS version.
- Whether the app reports LiDAR scene depth as available.
- Screenshot of the app while streaming.
- Terminal output showing valid frame count and reported depth dimensions.
- Any Xcode build errors or app connection errors, copied in full.

## Troubleshooting

- **Handshake timeout:** check that the mock/full backend is running on port `8000`, that the entered IP belongs to the laptop (not the phone or router gateway), and that the firewall permits incoming Python connections.
- **Connection refused:** confirm both devices are on the same Wi-Fi network and the server is bound to `0.0.0.0`, not only `127.0.0.1`.
- **Local network denied:** on iPhone, open **Settings → Privacy & Security → Local Network** and enable H2R Phone Sensor.
- **Camera permission denied:** open **Settings → Privacy & Security → Camera** and enable the app.
- **No LiDAR:** confirm the phone model supports ARKit scene depth; RGB-only streaming is still supported on ARKit-compatible devices.
- **Signing error:** select a valid Personal Team or Apple Developer Team in Xcode and use a unique bundle identifier.

## Build verification boundary

This package was assembled in a Linux environment. The project structure, property lists, shared scheme, Swift syntax parsing and mock protocol checks can be inspected here, but an Apple SDK/Xcode compile, code signing and physical iPhone run must be performed on macOS. Do not treat source parsing as an Xcode build.
