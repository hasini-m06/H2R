import SwiftUI
import ARKit
import AVFoundation
import ImageIO
import CoreImage
import CoreVideo
import CoreGraphics
import Combine

@main struct PhoneSensorApp: App {
    var body: some Scene { WindowGroup { SensorView() } }
}

struct SensorView: View {
    @StateObject private var gateway = SensorGateway()
    @State private var host = "192.168.1.100"
    @State private var port = "8000"
    var body: some View {
        VStack(spacing: 16) {
            Text("H2R Phone Sensor").font(.title2).bold()
            Text("RGB camera + optional LiDAR depth").foregroundStyle(.secondary)
            TextField("Laptop IP address", text: $host).textInputAutocapitalization(.never).autocorrectionDisabled().textFieldStyle(.roundedBorder)
            TextField("Port", text: $port).keyboardType(.numberPad).textFieldStyle(.roundedBorder)
            Text(gateway.status).font(.footnote).multilineTextAlignment(.center)
            Button(gateway.running ? "Stop streaming" : "Connect and stream") {
                if gateway.running { gateway.stop() }
                else if let p = UInt16(port), !host.isEmpty { gateway.start(host: host, port: p) }
                else { gateway.setStatus("Enter a valid laptop IP and port") }
            }.buttonStyle(.borderedProminent)
            Text("Backend endpoint: ws://LAPTOP_IP:8000/ws/phone").font(.caption2).foregroundStyle(.secondary)
        }.padding().textFieldStyle(.roundedBorder)
    }
}

final class SensorGateway: NSObject, ObservableObject, ARSessionDelegate {
    @Published private(set) var status = "Stopped"
    @Published private(set) var running = false
    private let session = ARSession()
    private var socket: URLSessionWebSocketTask?
    private var urlSession: URLSession?
    private let queue = DispatchQueue(label: "h2r.sensor.encode", qos: .userInitiated)
    private let ciContext = CIContext()
    private var lastSent = 0.0

    func setStatus(_ value: String) { DispatchQueue.main.async { self.status = value } }

    func start(host: String, port: UInt16) {
        guard ARWorldTrackingConfiguration.isSupported else { setStatus("ARKit world tracking unsupported"); return }
        guard let url = URL(string: "ws://\(host):\(port)/ws/phone") else { setStatus("Invalid server URL"); return }
        let config = ARWorldTrackingConfiguration()
        let depthSupported = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
        if depthSupported { config.frameSemantics.insert(.sceneDepth) }
        let sessionConfig = URLSessionConfiguration.default
        sessionConfig.timeoutIntervalForRequest = 10
        urlSession = URLSession(configuration: sessionConfig)
        socket = urlSession?.webSocketTask(with: url)
        socket?.resume()
        session.delegate = self
        session.run(config)
        running = true
        setStatus(depthSupported ? "Connecting · RGB + LiDAR available" : "Connecting · RGB only")
        receiveLoop()
    }

    func stop() {
        running = false
        session.pause()
        socket?.cancel(with: .goingAway, reason: nil)
        socket = nil
        urlSession?.invalidateAndCancel()
        urlSession = nil
        setStatus("Stopped")
    }

    private func receiveLoop() {
        socket?.receive { [weak self] result in
            guard let self, self.running else { return }
            switch result {
            case .success: self.receiveLoop()
            case .failure(let error): self.setStatus("WebSocket receive error: \(error.localizedDescription)")
            }
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard running, frame.timestamp - lastSent >= 0.10 else { return } // cap at 10 FPS
        lastSent = frame.timestamp
        queue.async { [weak self] in
            guard let self else { return }
            let ci = CIImage(cvPixelBuffer: frame.capturedImage)
            guard let jpeg = self.ciContext.jpegRepresentation(of: ci, colorSpace: CGColorSpaceCreateDeviceRGB(), options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.68]) else { return }
            let intr = frame.camera.intrinsics
            let transform = frame.camera.transform
            var depthData = Data()
            var confidenceData = Data()
            var depthWidth = 0, depthHeight = 0
            if let scene = frame.sceneDepth {
                depthWidth = CVPixelBufferGetWidth(scene.depthMap)
                depthHeight = CVPixelBufferGetHeight(scene.depthMap)
                depthData = Self.floatDepthBytes(scene.depthMap)
                if let confidence = scene.confidenceMap { confidenceData = Self.confidenceBytes(confidence) }
            }
            let depthPayload = depthData + confidenceData
            let metadata: [String: Any] = [
                "version": 1, "timestamp": frame.timestamp,
                "width": CVPixelBufferGetWidth(frame.capturedImage), "height": CVPixelBufferGetHeight(frame.capturedImage),
                "intrinsics": [intr.columns.0.x, intr.columns.1.y, intr.columns.2.x, intr.columns.2.y],
                "T_world_camera": (0..<4).map { r in (0..<4).map { c in transform[c][r] } },
                "tracking": String(describing: frame.camera.trackingState),
                "depth_available": !depthData.isEmpty, "depth_width": depthWidth, "depth_height": depthHeight,
                "depth_format": "float32_meters_then_confidence_u8", "rgb_length": jpeg.count,
                "depth_length": depthPayload.count
            ]
            guard let json = try? JSONSerialization.data(withJSONObject: metadata) else { return }
            var headerLength = UInt32(json.count).bigEndian
            var packet = Data([0x48, 0x32, 0x52, 0x31]) // H2R1
            packet.append(Data(bytes: &headerLength, count: 4))
            packet.append(json); packet.append(jpeg); packet.append(depthPayload)
            self.socket?.send(.data(packet)) { error in
                if let error { self.setStatus("WebSocket send error: \(error.localizedDescription)") }
                else { self.setStatus("Streaming · RGB \(jpeg.count / 1024) KB · depth \(depthWidth > 0 ? "available" : "off")") }
            }
        }
    }

    private static func floatDepthBytes(_ pixelBuffer: CVPixelBuffer) -> Data {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return Data() }
        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let stride = CVPixelBufferGetBytesPerRow(pixelBuffer) / MemoryLayout<Float32>.size
        let values = base.assumingMemoryBound(to: Float32.self)
        var result = Data(capacity: width * height * 4)
        for y in 0..<height { for x in 0..<width {
            var value = values[y * stride + x].isFinite ? values[y * stride + x] : 0
            withUnsafeBytes(of: &value) { result.append(contentsOf: $0) }
        }}
        return result
    }

    private static func confidenceBytes(_ pixelBuffer: CVPixelBuffer) -> Data {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return Data() }
        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let values = base.assumingMemoryBound(to: UInt8.self)
        var result = Data(capacity: width * height)
        for y in 0..<height { result.append(contentsOf: UnsafeBufferPointer(start: values + y * stride, count: width)) }
        return result
    }
}
