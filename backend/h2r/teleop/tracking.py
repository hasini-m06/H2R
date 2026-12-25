"""Optional MediaPipe Tasks adapter; importing H2R does not require the optional package."""
class MediaPipeTracker:
    def __init__(self, pose_model: str, hand_model: str):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("install H2R optional 'tracking' dependencies and provide Tasks model files") from exc
        self.mp=mp
        self.pose=mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=pose_model),running_mode=mp.tasks.vision.RunningMode.VIDEO))
        self.hands=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=hand_model),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2))
        self.last_ms=-1
    def process(self, rgb_frame, timestamp_ms: int):
        if timestamp_ms<=self.last_ms: raise ValueError("MediaPipe video timestamps must increase")
        self.last_ms=timestamp_ms
        image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=rgb_frame)
        return self.pose.detect_for_video(image,timestamp_ms),self.hands.detect_for_video(image,timestamp_ms)
