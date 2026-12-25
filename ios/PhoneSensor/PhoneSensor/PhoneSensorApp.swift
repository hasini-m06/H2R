import Foundation
import SwiftUI
import Combine
import ARKit
import AVFoundation
import CoreImage
import CoreVideo
import CoreGraphics
import ImageIO
import SceneKit
import UIKit

@main
struct PhoneSensorApp: App {
    var body: some Scene {
        WindowGroup {
            SensorView()
        }
    }
}

struct SensorView: View {
    @StateObject private var gateway = SensorGateway()
    @AppStorage("h2r.serverHost") private var host = "192.168.1.100"
    @AppStorage("h2r.serverPort") private var port = "8000"
    @Environment(\.scenePhase) private var scenePhase

    private var statusColor: Color {
        let value = gateway.status.lowercased()
        if value.contains("error") || value.contains("failed") || value.contains("lost") {
            return .red
        }
        if gateway.isStreaming {
            return .green
        }
        if gateway.running {
            return .orange
        }
        return .secondary
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    header
                    connectionCard

                    GroupBox {
                        VStack(alignment: .leading, spacing: 12) {
                            if gateway.cameraActive {
                                ARCameraPreview(session: gateway.previewSession)
                                    .frame(height: 230)
                                    .clipShape(RoundedRectangle(cornerRadius: 12))
                                    .overlay(alignment: .topLeading) {
                                        Text("LIVE CAMERA")
                                            .font(.caption2.weight(.bold))
                                            .padding(.horizontal, 9)
                                            .padding(.vertical, 5)
                                            .background(.black.opacity(0.68), in: Capsule())
                                            .foregroundStyle(.white)
                                            .padding(10)
                                    }
                            } else {
                                ZStack {
                                    RoundedRectangle(cornerRadius: 12)
                                        .fill(Color.secondary.opacity(0.10))
                                    VStack(spacing: 8) {
                                        Image(systemName: "camera.viewfinder")
                                            .font(.system(size: 34))
                                        Text("Camera preview appears after the backend connects")
                                            .font(.footnote)
                                            .multilineTextAlignment(.center)
                                            .foregroundStyle(.secondary)
                                    }
                                    .padding()
                                }
                                .frame(height: 150)
                            }

                            Divider()
                            InfoRow(title: "ARKit tracking", value: gateway.trackingStatus)
                            InfoRow(title: "LiDAR", value: gateway.depthDescription)
                            InfoRow(title: "Frames sent", value: "\(gateway.framesSent)")
                            InfoRow(title: "Send rate", value: String(format: "%.1f FPS", gateway.frameRate))
                            InfoRow(title: "Last RGB frame", value: gateway.lastFrameSize)
                        }
                    } label: {
                        Label("Sensor monitor", systemImage: "camera.depth")
                    }

                    GroupBox {
                        VStack(alignment: .leading, spacing: 8) {
                            Label("Tripod setup", systemImage: "camera.metering.center.weighted")
                                .font(.subheadline.weight(.semibold))
                            Text("For the first test, keep the tripod stable with the rear camera and LiDAR facing the workspace. Use landscape orientation where practical, keep the full table in view, and leave the app in the foreground while streaming.")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                            Text("This app streams sensor data only. It does not send servo or robot movement commands.")
                                .font(.footnote.weight(.medium))
                        }
                    } label: {
                        Label("Test notes", systemImage: "info.circle")
                    }
                }
                .padding()
            }
            .navigationTitle("H2R Phone Sensor")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Text("H2R")
                        .font(.caption.weight(.bold))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .tint(.blue)
        .onChange(of: scenePhase) { phase in
            if phase == .background && gateway.running {
                gateway.stop(withStatus: "Paused · app entered the background")
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Phone-to-laptop sensor bridge")
                .font(.title2.bold())
            Text("Streams ARKit RGB frames and, when supported, LiDAR scene depth to your H2R backend over the local network.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var connectionCard: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 13) {
                HStack(spacing: 9) {
                    Circle()
                        .fill(statusColor)
                        .frame(width: 10, height: 10)
                    Text(gateway.status)
                        .font(.subheadline.weight(.semibold))
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }

                Divider()

                VStack(alignment: .leading, spacing: 5) {
                    Text("Laptop IPv4 address")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    TextField("Example: 192.168.1.25", text: $host)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.numbersAndPunctuation)
                        .textFieldStyle(.roundedBorder)
                        .disabled(gateway.running)
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text("Backend port")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    TextField("8000", text: $port)
                        .keyboardType(.numberPad)
                        .textFieldStyle(.roundedBorder)
                        .disabled(gateway.running)
                }

                Button {
                    if gateway.running {
                        gateway.stop()
                    } else {
                        gateway.start(host: host, port: port)
                    }
                } label: {
                    Label(
                        gateway.running ? "Stop streaming" : "Connect and stream",
                        systemImage: gateway.running ? "stop.fill" : "dot.radiowaves.left.and.right"
                    )
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(gateway.running ? .red : .blue)

                Text("Destination: ws://\(host.trimmingCharacters(in: .whitespacesAndNewlines)):\(port)/ws/phone")
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        } label: {
            Label("Backend connection", systemImage: "wifi")
        }
    }
}

private struct InfoRow: View {
    let title: String
    let value: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(title)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .multilineTextAlignment(.trailing)
                .fontWeight(.medium)
                .textSelection(.enabled)
        }
        .font(.subheadline)
    }
}

private struct ARCameraPreview: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.scene = SCNScene()
        view.session = session
        view.automaticallyUpdatesLighting = false
        view.rendersContinuously = true
        return view
    }

    func updateUIView(_ view: ARSCNView, context: Context) {
        if view.session !== session {
            view.session = session
        }
    }
}

final class SensorGateway: NSObject, ObservableObject, ARSessionDelegate {
    @Published private(set) var status = "Not connected"
    @Published private(set) var running = false
    @Published private(set) var isStreaming = false
    @Published private(set) var cameraActive = false
    @Published private(set) var depthDescription = "Checking device support"
    @Published private(set) var trackingStatus = "Not started"
    @Published private(set) var framesSent = 0
    @Published private(set) var frameRate = 0.0
    @Published private(set) var lastFrameSize = "—"

    private let session = ARSession()
    var previewSession: ARSession { session }
    private let sessionQueue = DispatchQueue(label: "com.h2r.phonesensor.session", qos: .userInitiated)
    private let encodeQueue = DispatchQueue(label: "com.h2r.phonesensor.encode", qos: .userInitiated)
    private let stateLock = NSLock()
    private let ciContext = CIContext()

    private var socket: URLSessionWebSocketTask?
    private var urlSession: URLSession?
    private var active = false
    private var backendReady = false
    private var frameInFlight = false
    private var pendingFrame: ARFrame?
    private var generation = UUID()
    private var handshakeTimeout: DispatchWorkItem?
    private var supportsDepth = false
    private var activeConfiguration: ARWorldTrackingConfiguration?
    private var lastFrameTimestamp: TimeInterval = 0
    private var sentFrameTimes: [Date] = []

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = sessionQueue
        supportsDepth = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
        depthDescription = supportsDepth ? "Available · ARKit scene depth" : "Unavailable · RGB only"
    }

    func start(host rawHost: String, port rawPort: String) {
        guard !running else { return }

        let host = rawHost.trimmingCharacters(in: .whitespacesAndNewlines)
        guard Self.isValidIPv4(host) else {
            setStatus("Error: enter the laptop's IPv4 address, not localhost or the gateway")
            return
        }
        guard let portValue = UInt16(rawPort), portValue > 0 else {
            setStatus("Error: enter a valid port between 1 and 65535")
            return
        }
        guard ARWorldTrackingConfiguration.isSupported else {
            setStatus("Error: ARKit world tracking is not supported on this iPhone")
            return
        }

        var components = URLComponents()
        components.scheme = "ws"
        components.host = host
        components.port = Int(portValue)
        components.path = "/ws/phone"
        guard let url = components.url else {
            setStatus("Error: could not create the backend WebSocket address")
            return
        }

        let configuration = ARWorldTrackingConfiguration()
        if supportsDepth {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        configuration.planeDetection = [.horizontal]
        activeConfiguration = configuration
        lastFrameTimestamp = 0
        sentFrameTimes.removeAll()
        framesSent = 0
        frameRate = 0
        lastFrameSize = "—"
        isStreaming = false
        cameraActive = false
        trackingStatus = "Waiting for ARKit"

        let sessionConfiguration = URLSessionConfiguration.default
        sessionConfiguration.timeoutIntervalForRequest = 12
        sessionConfiguration.timeoutIntervalForResource = 0
        let newSession = URLSession(configuration: sessionConfiguration)
        let newSocket = newSession.webSocketTask(with: url)
        let connectionGeneration = UUID()

        stateLock.lock()
        generation = connectionGeneration
        active = true
        backendReady = false
        frameInFlight = false
        pendingFrame = nil
        socket = newSocket
        urlSession = newSession
        stateLock.unlock()

        running = true
        setStatus("Connecting · waiting for H2R1 backend handshake")

        let timeout = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            let shouldStop = self.active && self.generation == connectionGeneration && !self.backendReady
            self.stateLock.unlock()
            if shouldStop {
                self.stop(withStatus: "Error: backend did not send the H2R1 ready handshake")
            }
        }
        stateLock.lock()
        handshakeTimeout = timeout
        stateLock.unlock()
        DispatchQueue.main.asyncAfter(deadline: .now() + 12, execute: timeout)

        newSocket.resume()
        receiveLoop(for: newSocket, generation: connectionGeneration)
    }

    func stop(withStatus finalStatus: String = "Stopped") {
        stateLock.lock()
        let oldSocket = socket
        let oldSession = urlSession
        let timeout = handshakeTimeout
        generation = UUID()
        active = false
        backendReady = false
        frameInFlight = false
        pendingFrame = nil
        socket = nil
        urlSession = nil
        handshakeTimeout = nil
        stateLock.unlock()

        timeout?.cancel()
        session.pause()
        oldSocket?.cancel(with: .goingAway, reason: nil)
        oldSession?.invalidateAndCancel()

        DispatchQueue.main.async {
            self.running = false
            self.isStreaming = false
            self.cameraActive = false
            self.status = finalStatus
            self.trackingStatus = "Not started"
        }
    }

    private func receiveLoop(for task: URLSessionWebSocketTask, generation connectionGeneration: UUID) {
        task.receive { [weak self, weak task] result in
            guard let self, let task, self.isCurrent(connectionGeneration) else { return }

            switch result {
            case .success(.string(let message)):
                self.handleServerMessage(message, generation: connectionGeneration)
                if self.isCurrent(connectionGeneration) {
                    self.receiveLoop(for: task, generation: connectionGeneration)
                }
            case .success(.data):
                if self.isCurrent(connectionGeneration) {
                    self.receiveLoop(for: task, generation: connectionGeneration)
                }
            case .failure(let error):
                self.stop(withStatus: "Error: connection lost · \(error.localizedDescription)")
            @unknown default:
                self.stop(withStatus: "Error: unknown WebSocket response")
            }
        }
    }

    private func handleServerMessage(_ message: String, generation connectionGeneration: UUID) {
        guard let data = message.data(using: .utf8),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            setStatus("Connected · waiting for valid H2R1 handshake")
            return
        }

        if object["type"] as? String == "ready" {
            guard object["protocol"] as? String == "H2R1" else {
                stop(withStatus: "Error: backend protocol mismatch · expected H2R1")
                return
            }

            stateLock.lock()
            guard active && generation == connectionGeneration else {
                stateLock.unlock()
                return
            }
            let wasReady = backendReady
            backendReady = true
            let timeout = handshakeTimeout
            handshakeTimeout = nil
            stateLock.unlock()
            timeout?.cancel()

            guard !wasReady else { return }
            setStatus("Backend ready · starting iPhone camera")
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isCurrent(connectionGeneration), let configuration = self.activeConfiguration else { return }
                self.cameraActive = true
                self.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
            }
        } else if object["type"] as? String == "error" {
            let detail = object["message"] as? String ?? "backend rejected a frame"
            setStatus("Backend error: \(detail)")
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // Keep the preview responsive while bounding encode/network work. The
        // sender retains only one in-flight frame and the newest pending AR frame.
        guard frame.timestamp - lastFrameTimestamp >= (1.0 / 15.0) else { return }
        lastFrameTimestamp = frame.timestamp

        let tracking = Self.trackingDescription(frame.camera.trackingState)
        DispatchQueue.main.async { [weak self] in
            self?.trackingStatus = tracking
        }
        enqueueFrame(frame)
    }

    private func enqueueFrame(_ frame: ARFrame) {
        stateLock.lock()
        guard active && backendReady else {
            stateLock.unlock()
            return
        }
        let connectionGeneration = generation
        if frameInFlight {
            // Keep only the newest frame while a send is in flight. This bounds memory and latency.
            pendingFrame = frame
            stateLock.unlock()
            return
        }
        frameInFlight = true
        stateLock.unlock()

        encodeQueue.async { [weak self] in
            self?.encodeAndSend(frame: frame, generation: connectionGeneration)
        }
    }

    private func encodeAndSend(frame: ARFrame, generation connectionGeneration: UUID) {
        stateLock.lock()
        let canSend = active && backendReady && generation == connectionGeneration
        let targetSocket = socket
        stateLock.unlock()
        guard canSend, let targetSocket else {
            finishFrame(generation: connectionGeneration)
            return
        }

        autoreleasepool {
            let image = CIImage(cvPixelBuffer: frame.capturedImage)
            let jpegOptions: [CIImageRepresentationOption: Any] = [
                kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.68
            ]
            guard let jpeg = ciContext.jpegRepresentation(
                of: image,
                colorSpace: CGColorSpaceCreateDeviceRGB(),
                options: jpegOptions
            ) else {
                setStatus("Error: could not encode the camera frame")
                finishFrame(generation: connectionGeneration)
                return
            }

            var depthValues = Data()
            var confidenceValues = Data()
            var depthWidth = 0
            var depthHeight = 0
            var confidenceWidth = 0
            var confidenceHeight = 0

            if let sceneDepth = frame.sceneDepth {
                let depthMap = sceneDepth.depthMap
                if let bytes = Self.floatDepthBytes(depthMap) {
                    depthWidth = CVPixelBufferGetWidth(depthMap)
                    depthHeight = CVPixelBufferGetHeight(depthMap)
                    depthValues = bytes

                    if let confidenceMap = sceneDepth.confidenceMap,
                       CVPixelBufferGetWidth(confidenceMap) == depthWidth,
                       CVPixelBufferGetHeight(confidenceMap) == depthHeight,
                       let confidenceBytes = Self.confidenceBytes(confidenceMap) {
                        confidenceWidth = depthWidth
                        confidenceHeight = depthHeight
                        confidenceValues = confidenceBytes
                    }
                }
            }

            let depthPayload = depthValues + confidenceValues
            let intrinsics = frame.camera.intrinsics
            let transform = frame.camera.transform
            let rgbWidth = CVPixelBufferGetWidth(frame.capturedImage)
            let rgbHeight = CVPixelBufferGetHeight(frame.capturedImage)

            let metadata: [String: Any] = [
                "version": 1,
                "timestamp": frame.timestamp,
                "timestamp_clock": "ar_session_monotonic_seconds",
                "width": rgbWidth,
                "height": rgbHeight,
                "intrinsics": [intrinsics.columns.0.x, intrinsics.columns.1.y, intrinsics.columns.2.x, intrinsics.columns.2.y],
                "intrinsics_order": "fx_fy_cx_cy",
                "T_world_camera": (0..<4).map { row in (0..<4).map { column in transform[column][row] } },
                "transform_layout": "row_major",
                "tracking": Self.trackingDescription(frame.camera.trackingState),
                "depth_available": depthWidth > 0,
                "depth_width": depthWidth,
                "depth_height": depthHeight,
                "depth_format": depthWidth > 0 ? "float32_meters_little_endian" : "none",
                "depth_values_length": depthValues.count,
                "confidence_width": confidenceWidth,
                "confidence_height": confidenceHeight,
                "confidence_format": confidenceValues.isEmpty ? "none" : "uint8",
                "confidence_length": confidenceValues.count,
                "rgb_length": jpeg.count,
                "depth_length": depthPayload.count
            ]

            guard let json = try? JSONSerialization.data(withJSONObject: metadata, options: [.fragmentsAllowed]),
                  json.count <= 64 * 1024,
                  jpeg.count <= 8 * 1024 * 1024,
                  depthPayload.count <= 16 * 1024 * 1024 else {
                setStatus("Error: camera frame exceeded H2R1 packet limits")
                finishFrame(generation: connectionGeneration)
                return
            }

            var metadataLength = UInt32(json.count).bigEndian
            var packet = Data([0x48, 0x32, 0x52, 0x31]) // ASCII H2R1
            packet.append(Data(bytes: &metadataLength, count: MemoryLayout<UInt32>.size))
            packet.append(json)
            packet.append(jpeg)
            packet.append(depthPayload)

            targetSocket.send(.data(packet)) { [weak self] error in
                guard let self, self.isCurrent(connectionGeneration) else { return }
                if let error {
                    self.stop(withStatus: "Error: frame transmission failed · \(error.localizedDescription)")
                    return
                }
                self.recordSuccessfulFrame(byteCount: jpeg.count, generation: connectionGeneration)
                self.finishFrame(generation: connectionGeneration)
            }
        }
    }

    private func finishFrame(generation connectionGeneration: UUID) {
        stateLock.lock()
        guard generation == connectionGeneration else {
            stateLock.unlock()
            return
        }
        let nextFrame: ARFrame?
        if active && backendReady, let pending = pendingFrame {
            pendingFrame = nil
            nextFrame = pending
        } else {
            frameInFlight = false
            nextFrame = nil
        }
        stateLock.unlock()

        if let nextFrame {
            encodeQueue.async { [weak self] in
                self?.encodeAndSend(frame: nextFrame, generation: connectionGeneration)
            }
        }
    }

    private func recordSuccessfulFrame(byteCount: Int, generation connectionGeneration: UUID) {
        guard isCurrent(connectionGeneration) else { return }
        DispatchQueue.main.async {
            guard self.isCurrent(connectionGeneration) else { return }
            self.framesSent += 1
            self.isStreaming = true
            self.lastFrameSize = String(format: "%.0f KB", Double(byteCount) / 1024.0)

            let now = Date()
            self.sentFrameTimes.append(now)
            self.sentFrameTimes.removeAll { now.timeIntervalSince($0) > 2.0 }
            self.frameRate = Double(self.sentFrameTimes.count) / 2.0
            self.status = "Streaming · RGB and \(self.supportsDepth ? "LiDAR-capable" : "RGB-only")"
        }
    }

    private func isCurrent(_ connectionGeneration: UUID) -> Bool {
        stateLock.lock()
        let result = active && generation == connectionGeneration
        stateLock.unlock()
        return result
    }

    private func setStatus(_ value: String) {
        DispatchQueue.main.async {
            self.status = value
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        DispatchQueue.main.async {
            self.trackingStatus = "Interrupted · waiting for camera"
            if self.running {
                self.status = "Camera interrupted · return to the app to resume"
            }
        }
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        guard let configuration = activeConfiguration else { return }
        DispatchQueue.main.async {
            guard self.running else { return }
            self.status = "Camera resumed · reacquiring ARKit tracking"
            self.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        stop(withStatus: "Error: ARKit failed · \(error.localizedDescription)")
    }

    private static func isValidIPv4(_ host: String) -> Bool {
        let octets = host.split(separator: ".", omittingEmptySubsequences: false)
        guard octets.count == 4 else { return false }
        return octets.allSatisfy { part in
            guard !part.isEmpty, let value = Int(part), value >= 0, value <= 255 else { return false }
            return String(value) == part || (part.count > 1 && part.first == "0" && Int(part) == value)
        }
    }

    private static func trackingDescription(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal:
            return "Normal"
        case .notAvailable:
            return "Not available"
        case .limited(let reason):
            switch reason {
            case .initializing: return "Limited · initializing"
            case .excessiveMotion: return "Limited · move the phone more slowly"
            case .insufficientFeatures: return "Limited · add visible scene detail"
            case .relocalizing: return "Limited · relocalizing"
            @unknown default: return "Limited · unknown reason"
            }
        }
    }

    private static func floatDepthBytes(_ pixelBuffer: CVPixelBuffer) -> Data? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard bytesPerRow >= width * MemoryLayout<Float32>.size else { return nil }
        let stride = bytesPerRow / MemoryLayout<Float32>.size
        let values = baseAddress.assumingMemoryBound(to: Float32.self)
        var result = Data(capacity: width * height * MemoryLayout<UInt32>.size)

        for y in 0..<height {
            for x in 0..<width {
                let value = values[y * stride + x]
                let bits = (value.isFinite && value > 0 ? value : 0).bitPattern.littleEndian
                var littleEndianBits = bits
                withUnsafeBytes(of: &littleEndianBits) { result.append(contentsOf: $0) }
            }
        }
        return result
    }

    private static func confidenceBytes(_ pixelBuffer: CVPixelBuffer) -> Data? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard bytesPerRow >= width else { return nil }
        let values = baseAddress.assumingMemoryBound(to: UInt8.self)
        var result = Data(capacity: width * height)

        for y in 0..<height {
            result.append(contentsOf: UnsafeBufferPointer(start: values + y * bytesPerRow, count: width))
        }
        return result
    }
}
