#!/usr/bin/env python3
"""Minimal H2R1 receiver for testing the iPhone app without the full H2R backend."""
from __future__ import annotations

import asyncio
import json
import struct
import time
from typing import Any

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

MAGIC = b"H2R1"
MAX_META = 64 * 1024
MAX_RGB = 8 * 1024 * 1024
MAX_DEPTH = 16 * 1024 * 1024


def decode_packet(packet: bytes) -> tuple[dict[str, Any], bytes, bytes]:
    if len(packet) < 8 or packet[:4] != MAGIC:
        raise ValueError("invalid H2R1 packet header")
    metadata_length = struct.unpack("!I", packet[4:8])[0]
    if metadata_length < 2 or metadata_length > MAX_META or len(packet) < 8 + metadata_length:
        raise ValueError("invalid metadata length")

    try:
        metadata = json.loads(packet[8 : 8 + metadata_length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("metadata is not valid UTF-8 JSON") from exc
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")

    body = packet[8 + metadata_length :]
    rgb_length = metadata.get("rgb_length")
    depth_length = metadata.get("depth_length", 0)
    if not isinstance(rgb_length, int) or not isinstance(depth_length, int):
        raise ValueError("rgb_length and depth_length must be integers")
    if rgb_length < 1 or rgb_length > MAX_RGB or depth_length < 0 or depth_length > MAX_DEPTH:
        raise ValueError("payload length exceeds allowed bounds")
    if len(body) != rgb_length + depth_length:
        raise ValueError("declared payload lengths do not match packet bytes")

    rgb = body[:rgb_length]
    depth = body[rgb_length:]
    if len(rgb) < 4 or rgb[:2] != b"\xff\xd8" or rgb[-2:] != b"\xff\xd9":
        raise ValueError("RGB payload is not a complete JPEG")

    depth_available = metadata.get("depth_available") is True
    if depth_available:
        width = metadata.get("depth_width")
        height = metadata.get("depth_height")
        value_length = metadata.get("depth_values_length")
        confidence_length = metadata.get("confidence_length", 0)
        confidence_width = metadata.get("confidence_width", 0)
        confidence_height = metadata.get("confidence_height", 0)
        if not all(isinstance(v, int) for v in (width, height, value_length, confidence_length)):
            raise ValueError("depth dimensions and lengths must be integers")
        if width <= 0 or height <= 0 or width * height > 4_000_000:
            raise ValueError("invalid depth dimensions")
        expected_values = width * height * 4
        if value_length != expected_values:
            raise ValueError("Float32 depth payload length does not match dimensions")
        if confidence_length:
            if confidence_width != width or confidence_height != height:
                raise ValueError("confidence dimensions do not match depth dimensions")
            if confidence_length != width * height:
                raise ValueError("confidence payload length does not match dimensions")
        if len(depth) != value_length + confidence_length:
            raise ValueError("depth payload sections do not match depth_length")
    elif depth:
        raise ValueError("depth bytes supplied while depth_available is false")

    return metadata, rgb, depth


async def handler(websocket):
    request_path = websocket.request.path
    if request_path != "/ws/phone":
        await websocket.close(code=1008, reason="Use /ws/phone")
        return

    peer = websocket.remote_address
    print(f"\n[CONNECT] iPhone from {peer}")
    await websocket.send(json.dumps({"type": "ready", "protocol": "H2R1"}))
    frames = 0
    started = time.monotonic()

    try:
        async for message in websocket:
            if not isinstance(message, bytes):
                await websocket.send(json.dumps({"type": "error", "message": "binary H2R1 packets required"}))
                continue
            try:
                metadata, rgb, depth = decode_packet(message)
            except ValueError as exc:
                await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
                print(f"[REJECTED] {exc}")
                continue

            frames += 1
            if frames == 1 or frames % 10 == 0:
                elapsed = max(time.monotonic() - started, 0.001)
                fps = frames / elapsed
                rgb_size = f"{metadata.get('width', '?')}x{metadata.get('height', '?')}"
                if metadata.get("depth_available"):
                    depth_size = f"{metadata['depth_width']}x{metadata['depth_height']}"
                    depth_label = f"LiDAR {depth_size} ({len(depth)} B)"
                else:
                    depth_label = "RGB-only"
                print(
                    f"[FRAME {frames:05d}] RGB {rgb_size} ({len(rgb)} B) | "
                    f"{depth_label} | tracking={metadata.get('tracking', 'unknown')} | "
                    f"avg={fps:.1f} FPS"
                )
    except ConnectionClosed:
        pass
    finally:
        print(f"[DISCONNECT] received {frames} valid frames")


async def main() -> None:
    print("H2R1 mock receiver listening on ws://0.0.0.0:8000/ws/phone")
    print("Connect the iPhone and this Mac to the same Wi-Fi network.")
    async with serve(handler, "0.0.0.0", 8000, max_size=24 * 1024 * 1024, ping_interval=20, ping_timeout=20):
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nMock receiver stopped.")
