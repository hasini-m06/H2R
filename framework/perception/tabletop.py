"""Fixed camera over a table: 4+ known points -> homography, then HSV colour cubes and targets in arm-frame metres.

  python -m framework.perception.tabletop --camera webcam --size 640x480 --out calib.json \
      --points "0.20,0.15 0.40,0.15 0.40,-0.15 0.20,-0.15 0.30,0.0"

``--points`` are table x,y in the ARM's base frame (touch each mark with the gripper tip and read it off).
The first 4 fit the homography; every further point only checks it (4 points alone always fit with zero error).
Click the marks in the same order, or pass ``--pixels "u,v ..."`` when there is no window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from framework.perception.video_task import colour_mask

KNOWLEDGE = Path(__file__).resolve().parents[1] / "tasks" / "pickplace_knowledge.json"


def _apply(h, points):
    p = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(np.size(points) // 2)] @ h.T
    return p[:, :2] / p[:, 2:]


class Calibration:
    """Pixel -> table homography. The check is recomputed from the raw points, never trusted from a file."""

    def __init__(self, pixels, table, size, max_error_m: float):
        import cv2  # noqa: PLC0415

        self.pixels, self.table = np.asarray(pixels, float), np.asarray(table, float)
        self.size = (int(size[0]), int(size[1]))  # width, height
        self.error_m, self.h, self.passed = float("inf"), None, False
        n = len(self.pixels)
        if self.pixels.shape != (n, 2) or self.table.shape != (n, 2) or n < 5:
            raise ValueError("need >= 5 matching pixel/table points: 4 to fit and at least 1 to check")
        for pts in (self.pixels[:4], self.table[:4]):
            for i in range(4):
                a, b, c = np.delete(pts, i, axis=0)
                u, v = b - a, c - a
                if abs(u[0] * v[1] - u[1] * v[0]) < 1e-3 * np.ptp(pts, axis=0).max() ** 2:
                    raise ValueError("degenerate calibration: three of the first 4 points are (nearly) in a line")
        gap = np.linalg.norm(self.table[4:, None] - self.table[None, :4], axis=2).min()
        if gap < 0.15 * np.ptp(self.table[:4], axis=0).max():
            raise ValueError("a check point sits on a fit point, so it checks nothing; put it near the middle")
        fit, _ = cv2.findHomography(self.pixels[:4], self.table[:4])
        if fit is None:
            raise ValueError("homography fit failed")
        self.error_m = float(np.linalg.norm(_apply(fit, self.pixels[4:]) - self.table[4:], axis=1).max())
        self.h, _ = cv2.findHomography(self.pixels, self.table)
        self.passed = bool(self.error_m <= max_error_m)

    def to_table(self, pixels) -> np.ndarray:
        return _apply(self.h, pixels)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"size": self.size, "pixels": self.pixels.tolist(), "table": self.table.tolist()}))

    @classmethod
    def load(cls, path, max_error_m: float) -> "Calibration":
        d = json.loads(Path(path).read_text())
        return cls(d["pixels"], d["table"], d["size"], max_error_m)


def detect(rgb: np.ndarray, calib: Calibration, k: dict) -> dict:
    """``{"cube": {colour: (x, y)}, "target": {colour: (x, y)}, "pixels": {(kind, colour): contour}}``.

    Cube and target share colours, so they are told apart by area on the table. The largest blob wins.
    """
    import cv2  # noqa: PLC0415

    if (rgb.shape[1], rgb.shape[0]) != calib.size:
        raise ValueError(f"frame is {rgb.shape[1]}x{rgb.shape[0]} but the calibration was made at {calib.size}")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out, best = {"cube": {}, "target": {}, "pixels": {}}, {}
    for colour in k["colours"]:
        mask = colour_mask(hsv, colour, k["hsv"]).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area_px = cv2.contourArea(c)
            (_, _), (w, h), _ = cv2.minAreaRect(c)
            if area_px < 30 or area_px < 0.65 * w * h:  # noise, or not a compact square-ish blob
                continue
            area = cv2.contourArea(calib.to_table(c).astype(np.float32))
            for kind in ("cube", "target"):
                lo, hi = k[f"{kind}_area_m2"]
                if lo <= area <= hi and area > best.get((kind, colour), 0):
                    best[kind, colour] = area
                    m = cv2.moments(c)
                    xy = calib.to_table([m["m10"] / m["m00"], m["m01"] / m["m00"]])[0]
                    if kind == "cube" and k["camera_height_m"]:
                        # The cube top is above the table plane: pull it back toward the point under the camera.
                        # shortcut: assumes the camera looks straight down and ignores visible side faces.
                        nadir = calib.to_table([calib.size[0] / 2, calib.size[1] / 2])[0]
                        xy = nadir + (xy - nadir) * (1 - k["cube_height_m"] / k["camera_height_m"])
                    out[kind][colour] = (float(xy[0]), float(xy[1]))
                    out["pixels"][kind, colour] = c
    return out


def main(argv=None) -> int:
    import cv2  # noqa: PLC0415

    from framework.runtime.camera import open_camera
    from framework.runtime.types import CameraSpec

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="webcam")
    ap.add_argument("--size", default="640x480", help="WxH; use the same when running")
    ap.add_argument("--points", required=True)
    ap.add_argument("--pixels", help="skip the window")
    ap.add_argument("--save-frame", help="write the calibration frame to this image and exit")
    ap.add_argument("--knowledge", default=str(KNOWLEDGE))
    ap.add_argument("--out", default="calib.json")
    a = ap.parse_args(argv)
    w, h = map(int, a.size.split("x"))
    table = [list(map(float, p.split(","))) for p in a.points.split()]
    if a.pixels:
        pixels = [list(map(float, p.split(","))) for p in a.pixels.split()]
    else:
        cam = open_camera(a.camera, CameraSpec(name="table", height=h, width=w))
        for _ in range(5):  # let exposure settle
            bgr = cam.read()[..., ::-1].copy()
        cam.close()
        if a.save_frame:
            cv2.imwrite(a.save_frame, bgr)
            return 0
        pixels = []

        def click(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN and len(pixels) < len(table):
                pixels.append([x, y])
                cv2.drawMarker(bgr, (x, y), (0, 255, 0))
                cv2.putText(bgr, str(len(pixels)), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.namedWindow("calibrate")
        cv2.setMouseCallback("calibrate", click)
        while len(pixels) < len(table):
            cv2.imshow("calibrate", bgr)
            if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                return 1
        cv2.destroyAllWindows()
    calib = Calibration(pixels, table, (w, h), json.loads(Path(a.knowledge).read_text())["max_calibration_error_m"])
    print(f"check-point error {calib.error_m * 1000:.1f} mm -> {'PASS' if calib.passed else 'FAIL'}")
    if not calib.passed:
        return 1
    calib.save(a.out)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
