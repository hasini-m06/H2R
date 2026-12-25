import cv2

def detect_aruco(frame_bgr, dictionary_id=cv2.aruco.DICT_4X4_50):
    dictionary=cv2.aruco.getPredefinedDictionary(dictionary_id)
    params=cv2.aruco.DetectorParameters()
    corners,ids,_=cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(frame_bgr)
    if ids is None: return []
    return [{"id":int(marker_id),"corners":corner.reshape(4,2).tolist()} for marker_id,corner in zip(ids[:,0],corners)]
