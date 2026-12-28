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

def detect_experimental_candidates(frame_bgr, min_area: float = 350):
    """Color-independent geometric candidates; callers must validate with depth."""
    hsv=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([0,70,55],np.uint8),np.array([179,255,255],np.uint8))
    kernel=np.ones((3,3),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for contour in contours:
        area=float(cv2.contourArea(contour))
        if area < min_area: continue
        perimeter=cv2.arcLength(contour,True)
        if perimeter<=0: continue
        polygon=cv2.approxPolyDP(contour,0.035*perimeter,True)
        x,y,w,h=cv2.boundingRect(contour)
        ratio=min(w,h)/max(w,h)
        hull_area=float(cv2.contourArea(cv2.convexHull(contour)))
        solidity=area/hull_area if hull_area else 0.0
        if not 0.52<=ratio<=1.9 or not 4<=len(polygon)<=8 or solidity<0.78: continue
        moments=cv2.moments(contour)
        if moments['m00']<=0: continue
        pixels=hsv[y:y+h,x:x+w]
        local=np.zeros((h,w),np.uint8)
        cv2.drawContours(local,[contour-np.array([[[x,y]]])],-1,255,-1)
        samples=pixels[local>0]
        hue=samples[:,0]
        counts={
            'red':int(np.count_nonzero((hue<=12)|(hue>=170))),
            'yellow':int(np.count_nonzero((hue>=18)&(hue<=38))),
            'green':int(np.count_nonzero((hue>=38)&(hue<=88))),
            'blue':int(np.count_nonzero((hue>=90)&(hue<=135))),
        }
        colour=max(counts,key=counts.get) if samples.size and max(counts.values())/len(samples)>=0.45 else 'unknown'
        geometry=float(np.clip(0.35*solidity+0.35*ratio+0.3*(1-abs(len(polygon)-4)/8),0,1))
        result.append({'colour':colour,'pixel':(moments['m10']/moments['m00'],moments['m01']/moments['m00']),
            'area':area,'confidence':geometry,'contour':contour,'bbox':(int(x),int(y),int(w),int(h)),
            'geometry':{'vertices':len(polygon),'solidity':solidity,'aspect_ratio':ratio}})
    # Suppress duplicate masks/contours with deterministic IoU NMS.
    kept=[]
    for item in sorted(result,key=lambda d:d['confidence'],reverse=True):
        x,y,w,h=item['bbox']; duplicate=False
        for prior in kept:
            a,b,c,d=prior['bbox']; ix=max(0,min(x+w,a+c)-max(x,a)); iy=max(0,min(y+h,b+d)-max(y,b))
            union=w*h+c*d-ix*iy
            if union and ix*iy/union>0.5: duplicate=True; break
        if not duplicate: kept.append(item)
    return kept
