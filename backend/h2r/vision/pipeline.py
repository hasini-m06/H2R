"""Frame-level cube perception with explicit calibration and no robot actuation."""
from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np
from h2r.vision.aruco import detect_aruco
from h2r.vision.depth import arkit_depth_pixel_to_world
from h2r.vision.spatial import TableFrame, localize_rgb_region
from h2r.vision.workspace import WorkspaceMap, detect_cubes, detect_experimental_candidates

@dataclass
class VisionResult:
    width: int
    height: int
    markers: list[dict[str, Any]]
    cubes: list[dict[str, Any]]
    calibrated: bool

class CubeVision:
    def __init__(self, thresholds: dict | None = None, min_area: float = 350, detector_mode: str = 'legacy'):
        self.thresholds=thresholds or {
            'red': ([0,100,70],[12,255,255]),
            'green': ([38,65,55],[88,255,255]),
            'blue': ([90,75,55],[135,255,255]),
            'yellow': ([18,90,80],[38,255,255]),
        }
        self.min_area=min_area
        if detector_mode not in ('legacy','experimental'):
            raise ValueError('detector_mode must be legacy or experimental')
        self.detector_mode=detector_mode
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
        raw=(detect_cubes(frame_bgr,self.thresholds,self.min_area) if self.detector_mode=='legacy'
             else detect_experimental_candidates(frame_bgr,self.min_area))
        cubes=[]; seen=set(); next_tracks={}
        for item in raw:
            u,v=item['pixel']
            if self.detector_mode=='experimental':
                if depth_m is None or intrinsics is None or T_world_camera is None:
                    continue
                depth_array=np.asarray(depth_m,dtype=np.float32)
                if depth_array.ndim!=2: continue
                dh,dw=depth_array.shape;fh,fw=frame_bgr.shape[:2]
                x,y,w,h=map(int,item['bbox'])
                x0=max(0,min(dw-1,int(x*dw/fw)));x1=max(x0+1,min(dw,int((x+w)*dw/fw)))
                y0=max(0,min(dh-1,int(y*dh/fh)));y1=max(y0+1,min(dh,int((y+h)*dh/fh)))
                pad=max(2,int(round(min(x1-x0,y1-y0)*0.18)))
                ox0=max(0,x0-pad);ox1=min(dw,x1+pad);oy0=max(0,y0-pad);oy1=min(dh,y1+pad)
                local=depth_array[oy0:oy1,ox0:ox1]
                inner=depth_array[y0:y1,x0:x1]
                ring_mask=np.ones(local.shape,dtype=bool);ring_mask[y0-oy0:y1-oy0,x0-ox0:x1-ox0]=False
                ring=local[ring_mask];ring=ring[np.isfinite(ring)&(ring>=0.08)&(ring<=5.0)]
                inside=inner[np.isfinite(inner)&(inner>=0.08)&(inner<=5.0)]
                if len(inside)<12 or len(ring)<12 or abs(float(np.median(inside))-float(np.median(ring)))<0.008:
                    continue
            xyz=None
            if self.workspace is not None:
                x,y=self.workspace.pixel_to_mm(u,v)
                if self.table_polygon is not None and cv2.pointPolygonTest(self.table_polygon,(float(x),float(y)),False)<0: continue
                xyz={'x_mm':x,'y_mm':y}
            matches=[(key,track) for key,track in self._tracks.items() if key not in seen and
                     (self.detector_mode=='experimental' or track[0]==item['colour'])]
            previous=min(matches,key=lambda pair:(pair[1][1]-u)**2+(pair[1][2]-v)**2,default=None)
            if previous is not None and (previous[1][1]-u)**2+(previous[1][2]-v)**2<=60**2:
                track_id=previous[0];seen.add(track_id);streak=previous[1][3]+1
            else:
                track_id=f"cube-{self._next_id}";self._next_id+=1;streak=1
            next_tracks[track_id]=(item['colour'],float(u),float(v),streak)
            if self.detector_mode=='experimental' and streak<2:
                continue
            world_xyz=None;world_region=None;depth_quality=None;table_xyz=None;camera_surface=None;surface_distance=None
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
                    camera_surface=region['camera_surface_arkit_m']
                    surface_distance=region['surface_distance_m']
                    depth_quality=region['depth_quality']
                    visibility={'state':region['visibility'],'occlusion':region['occlusion']}
                    dimensions=region['dimensions']
                    if region.get('table_position_m') is not None:
                        table_xyz=region['table_position_m']
                except ValueError:
                    # Keep the RGB detection and make unsupported 3D attributes explicit.
                    pass
            if self.detector_mode=='experimental' and (depth_quality is None or depth_quality.get('valid_samples',0)<12
                    or depth_quality.get('coverage',0)<0.12):
                continue
            cube={'id':track_id,'colour':item['colour'],'pixel':[float(u),float(v)],'bbox':[int(n) for n in item['bbox']],
                'area_px':float(item['area']),'confidence':float(item['confidence']),'workspace_mm':xyz,
                'world_surface_m':world_xyz,'table_position_m':table_xyz,
                'class':'cube','detector_mode':self.detector_mode,
                'camera_surface_arkit_m':camera_surface,'surface_distance_mm':None if surface_distance is None else float(surface_distance*1000),
                'camera_center_arkit_m':None,'camera_center_distance_mm':None,
                'world_region_m':world_region,
                'table_position_mm':({axis:float(value*1000) for axis,value in table_xyz.items()} if table_xyz else None),
                'dimensions':dimensions,'visibility':visibility,'depth_quality':depth_quality,
                'timestamp':None if timestamp is None else float(timestamp)}
            cubes.append(cube)
        self._tracks=next_tracks
        return VisionResult(frame_bgr.shape[1],frame_bgr.shape[0],markers,cubes,self.workspace is not None)

def decode_jpeg(payload: bytes):
    if not isinstance(payload,(bytes,bytearray)) or len(payload)<4 or payload[:2]!=b'\xff\xd8' or payload[-2:]!=b'\xff\xd9':
        raise ValueError('invalid or incomplete JPEG frame')
    arr=np.frombuffer(payload,dtype=np.uint8)
    frame=cv2.imdecode(arr,cv2.IMREAD_COLOR)
    if frame is None: raise ValueError('invalid JPEG frame')
    return frame
