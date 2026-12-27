"""Frame-level cube perception with explicit calibration and no robot actuation."""
from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np
from h2r.vision.aruco import detect_aruco
from h2r.vision.depth import arkit_depth_pixel_to_world
from h2r.vision.spatial import TableFrame, localize_rgb_region
from h2r.vision.workspace import WorkspaceMap, detect_cubes

@dataclass
class VisionResult:
    width: int
    height: int
    markers: list[dict[str, Any]]
    cubes: list[dict[str, Any]]
    calibrated: bool

class CubeVision:
    def __init__(self, thresholds: dict | None = None, min_area: float = 350):
        self.thresholds=thresholds or {
            'red': ([0,100,70],[12,255,255]),
            'green': ([38,65,55],[88,255,255]),
            'blue': ([90,75,55],[135,255,255]),
            'yellow': ([18,90,80],[38,255,255]),
        }
        self.min_area=min_area
        self.workspace: WorkspaceMap | None=None
        self.table_polygon: np.ndarray | None=None
        self._tracks: dict[str,tuple[str,float,float,int]]={}
        self._next_id=1

    def calibrate(self, image_corners, table_corners_mm):
        table=np.asarray(table_corners_mm,dtype=np.float32)
        self.workspace=WorkspaceMap(np.asarray(image_corners,dtype=np.float32),table)
        self.table_polygon=table

    def process(self, frame_bgr, *, depth_m=None, depth_confidence=None, intrinsics=None,
                T_world_camera=None, table_frame: TableFrame | None = None,
                timestamp: float | None = None) -> VisionResult:
        if frame_bgr is None or not isinstance(frame_bgr,np.ndarray) or frame_bgr.ndim!=3 or frame_bgr.shape[2]!=3:
            raise ValueError('expected BGR image')
        markers=detect_aruco(frame_bgr)
        raw=detect_cubes(frame_bgr,self.thresholds,self.min_area)
        cubes=[]; seen=set(); next_tracks={}
        for item in raw:
            u,v=item['pixel']
            xyz=None
            if self.workspace is not None:
                x,y=self.workspace.pixel_to_mm(u,v)
                if self.table_polygon is not None and cv2.pointPolygonTest(self.table_polygon,(float(x),float(y)),False)<0: continue
                xyz={'x_mm':x,'y_mm':y}
            matches=[(key,track) for key,track in self._tracks.items() if key not in seen and track[0]==item['colour']]
            previous=min(matches,key=lambda pair:(pair[1][1]-u)**2+(pair[1][2]-v)**2,default=None)
            if previous is not None and (previous[1][1]-u)**2+(previous[1][2]-v)**2<=60**2:
                track_id=previous[0];seen.add(track_id)
            else:
                track_id=f"cube-{self._next_id}";self._next_id+=1
            next_tracks[track_id]=(item['colour'],float(u),float(v),0)
            world_xyz=None;world_region=None;depth_quality=None;table_xyz=None
            visibility={'state':'depth_unavailable','occlusion':'unknown'}
            dimensions={'status':'unavailable','reason':'valid RGB-D surface observations are unavailable'}
            if depth_m is not None:
                depth_array=np.asarray(depth_m,dtype=np.float32)
                if depth_array.ndim!=2 or intrinsics is None or T_world_camera is None:
                    raise ValueError('depth localization requires 2D depth, intrinsics, and T_world_camera')
                confidence_array=None if depth_confidence is None else np.asarray(depth_confidence)
                if confidence_array is not None and confidence_array.shape!=depth_array.shape: raise ValueError('depth confidence dimensions must match depth')
                dh,dw=depth_array.shape; fh,fw=frame_bgr.shape[:2]
                du=max(0,min(dw-1,int(round(u*dw/fw))));dv=max(0,min(dh-1,int(round(v*dh/fh))));radius=2
                y0,y1=max(0,dv-radius),min(dh,dv+radius+1);x0,x1=max(0,du-radius),min(dw,du+radius+1)
                patch=depth_array[y0:y1,x0:x1]
                conf_patch=None if confidence_array is None else confidence_array[y0:y1,x0:x1]
                valid=np.isfinite(patch)&(patch>0)
                if conf_patch is not None:
                    valid &= conf_patch>=1
                samples=patch[valid]
                if samples.size:
                    sample=float(np.median(samples));confidence_value=None
                    if conf_patch is not None: confidence_value=int(np.median(conf_patch[valid]))
                    world=arkit_depth_pixel_to_world(u,v,sample,tuple(intrinsics),T_world_camera,confidence_value)
                    if world is not None:
                        world_xyz={'x_m':world[0],'y_m':world[1],'z_m':world[2]}
                        depth_quality={'samples':int(samples.size),'median_depth_m':sample,'confidence':confidence_value}
                contour=np.asarray(item['contour']).reshape(-1,2)
                try:
                    region=localize_rgb_region(depth_array,depth_confidence,tuple(intrinsics),T_world_camera,
                        frame_bgr.shape[:2],contour,table_frame)
                    world_region=region['world_position_m']
                    depth_quality=region['depth_quality']
                    visibility={'state':region['visibility'],'occlusion':region['occlusion']}
                    dimensions=region['dimensions']
                    if region.get('table_position_m') is not None:
                        table_xyz=region['table_position_m']
                except ValueError:
                    # Keep the RGB detection and make unsupported 3D attributes explicit.
                    pass
            cube={'id':track_id,'colour':item['colour'],'pixel':[float(u),float(v)],'bbox':[int(n) for n in item['bbox']],
                'area_px':float(item['area']),'confidence':float(item['confidence']),'workspace_mm':xyz,
                'world_surface_m':world_xyz,'table_position_m':table_xyz,
                'world_region_m':world_region,
                'table_position_mm':({axis:float(value*1000) for axis,value in table_xyz.items()} if table_xyz else None),
                'dimensions':dimensions,'visibility':visibility,'depth_quality':depth_quality,
                'timestamp':None if timestamp is None else float(timestamp)}
            cubes.append(cube)
        self._tracks=next_tracks
        return VisionResult(frame_bgr.shape[1],frame_bgr.shape[0],markers,cubes,self.workspace is not None)

def decode_jpeg(payload: bytes):
    arr=np.frombuffer(payload,dtype=np.uint8)
    frame=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if frame is None: raise ValueError('invalid JPEG frame')
    return frame
