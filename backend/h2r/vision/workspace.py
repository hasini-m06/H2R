import cv2
import numpy as np

class WorkspaceMap:
    """Four image corners mapped to measured table corners, in millimetres."""
    def __init__(self, pixels: np.ndarray, table_mm: np.ndarray):
        if np.shape(pixels) != (4,2) or np.shape(table_mm) != (4,2):
            raise ValueError("exactly four corresponding 2D corners are required")
        src=np.asarray(pixels,np.float32); dst=np.asarray(table_mm,np.float32)
        if not np.isfinite(src).all() or not np.isfinite(dst).all(): raise ValueError("calibration corners must be finite")
        if abs(cv2.contourArea(src))<1.0 or abs(cv2.contourArea(dst))<1.0: raise ValueError("calibration corners are degenerate")
        self.matrix = cv2.getPerspectiveTransform(src,dst)
        if not np.isfinite(self.matrix).all() or abs(np.linalg.det(self.matrix))<1e-12: raise ValueError("invalid workspace homography")
    def pixel_to_mm(self, u: float, v: float) -> tuple[float,float]:
        point = cv2.perspectiveTransform(np.array([[[u,v]]],np.float32), self.matrix)[0,0]
        return float(point[0]), float(point[1])

def segment_hsv(frame_bgr, lower, upper):
    hsv=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array(lower,dtype=np.uint8),np.array(upper,dtype=np.uint8))
    kernel=np.ones((3,3),np.uint8)
    return cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)

def detect_cubes(frame_bgr, thresholds: dict, min_area: float = 300):
    detections=[]
    # One full-frame BGR -> HSV conversion is expensive at iPhone resolution.
    # Reuse it across every colour mask instead of repeating it per threshold.
    hsv=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2HSV)
    kernel=np.ones((3,3),np.uint8)
    for colour,(lower,upper) in thresholds.items():
        mask=cv2.inRange(hsv,np.array(lower,dtype=np.uint8),np.array(upper,dtype=np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area=cv2.contourArea(contour)
            if area < min_area: continue
            x,y,w,h=cv2.boundingRect(contour)
            if min(w,h)/max(w,h) < .55: continue
            m=cv2.moments(contour)
            if m["m00"] == 0: continue
            detections.append({"colour":colour,"pixel":(m["m10"]/m["m00"],m["m01"]/m["m00"]),"area":area,"confidence":min(1.0,area/(w*h)),"contour":contour})
            detections[-1]["bbox"]=(int(x),int(y),int(w),int(h))
    return detections
