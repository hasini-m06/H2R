import numpy as np

def depth_pixel_to_camera(u: float,v: float,depth_m: float,intrinsics: tuple[float,float,float,float],min_confidence: int=1,confidence: int=2):
    if confidence<min_confidence or not np.isfinite(depth_m) or depth_m<=0: return None
    fx,fy,cx,cy=intrinsics
    if not np.isfinite((fx,fy,cx,cy)).all() or min(fx,fy)<=0: raise ValueError("invalid camera intrinsics")
    return ((u-cx)*depth_m/fx,(v-cy)*depth_m/fy,depth_m)

def transform_point(point, transform):
    matrix=np.asarray(transform,dtype=float)
    if matrix.shape!=(4,4): raise ValueError("transform must be 4x4")
    result=matrix@np.array([*point,1.0])
    if abs(result[3])<1e-12: raise ValueError("invalid homogeneous transform")
    return tuple((result[:3]/result[3]).tolist())

def arkit_depth_pixel_to_world(u: float,v: float,depth_m: float,intrinsics: tuple[float,float,float,float],T_world_camera,confidence: int|None=None,min_confidence: int=1):
    """Back-project an aligned ARKit sceneDepth sample to ARKit world metres.

    `depth_m` is positive camera-forward range; ARKit camera axes are +X right,
    +Y up, -Z forward. The camera transform is row-major T_world_camera.
    """
    if confidence is not None and confidence<min_confidence: return None
    point=depth_pixel_to_camera(u,v,depth_m,intrinsics,min_confidence=0,confidence=1)
    if point is None: return None
    x_right,y_down,z_forward=point
    return transform_point((x_right,-y_down,-z_forward),T_world_camera)
