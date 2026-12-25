import json
import struct
import unittest

from run_mock_server import decode_packet


def make_packet(metadata, rgb=b"\xff\xd8example-jpeg\xff\xd9", depth=b""):
    metadata = dict(metadata)
    metadata["rgb_length"] = len(rgb)
    metadata["depth_length"] = len(depth)
    raw = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return b"H2R1" + struct.pack("!I", len(raw)) + raw + rgb + depth


class PhonePacketTests(unittest.TestCase):
    def test_rgb_only_packet(self):
        metadata, rgb, depth = decode_packet(make_packet({"depth_available": False}))
        self.assertEqual(metadata["depth_available"], False)
        self.assertTrue(rgb.startswith(b"\xff\xd8"))
        self.assertEqual(depth, b"")

    def test_depth_and_confidence_packet(self):
        width, height = 4, 3
        values = bytes(width * height * 4)
        confidence = bytes(width * height)
        depth = values + confidence
        meta = {
            "depth_available": True,
            "depth_width": width,
            "depth_height": height,
            "depth_values_length": len(values),
            "confidence_width": width,
            "confidence_height": height,
            "confidence_length": len(confidence),
        }
        decoded, _, payload = decode_packet(make_packet(meta, depth=depth))
        self.assertEqual(decoded["depth_width"], width)
        self.assertEqual(len(payload), len(values) + len(confidence))

    def test_rejects_wrong_depth_length(self):
        meta = {
            "depth_available": True,
            "depth_width": 4,
            "depth_height": 3,
            "depth_values_length": 47,
            "confidence_length": 0,
        }
        with self.assertRaisesRegex(ValueError, "Float32 depth payload length"):
            decode_packet(make_packet(meta, depth=bytes(47)))

    def test_rejects_wrong_packet_header(self):
        with self.assertRaisesRegex(ValueError, "header"):
            decode_packet(b"NOPE" + bytes(20))


if __name__ == "__main__":
    unittest.main()
