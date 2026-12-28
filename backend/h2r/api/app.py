from pathlib import Path
from datetime import datetime, timezone
from math import isfinite
import asyncio, json, time, os
from collections import deque
from threading import Lock, RLock
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from h2r.robot.safety import SafetyState
from h2r.robot.profile import load_profile
from h2r.robot.simulation import SimulatedArm
from h2r.robot.model import UnreachableTarget
from h2r.sorting.planner import SortPlan
from h2r.teleop.pipeline import TeleopPipeline, TeleopObservation
from h2r.vision.pipeline import CubeVision, decode_jpeg
from h2r.vision.spatial import TableFrame, calibrate_table_frame, colorize_depth_jpeg, localize_rgb_region
from h2r.phone_protocol import decode_packet, decode_depth_payload

ROOT=Path(__file__).resolve().parents[3]
app=FastAPI(title='H2R Robotics API',version='0.3.0')
app.add_middleware(CORSMiddleware,allow_origins=['app://code-red','http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['GET','POST'],allow_headers=['*'])
detector_mode=os.environ.get('H2R_VISION_DETECTOR','legacy').strip().lower()
safety=SafetyState(); plan=SortPlan(); teleop=TeleopPipeline(); vision=CubeVision(detector_mode=detector_mode); vision_lock=Lock(); simulation=SimulatedArm(); latest_phone_jpeg=b''; latest_phone_depth_jpeg=b''; latest_phone_depth_info={'available':False}; latest_phone_depth_preview_at=0.0; latest_phone_depth_frame_id=0; latest_phone_frame_id=0
table_frame: TableFrame | None=None
bin_regions: dict[str,dict]= {}
spatial_lock=RLock()
latest_rgbd: dict | None=None
latest={'mode':'simulated','hardware_enabled':False,'teleop_enabled':False,'estop':False,'calibration_complete':False,'movement_state':'held','target_mm':None,'commanded_joints_deg':list(simulation.joints),'simulated_end_effector_mm':[150.0,0.0,100.0],'tracking':{'state':'unavailable','confidence':0.0},'camera':{'state':'disconnected'},'cubes':[],'bins':[],'phone':{'connected':False},'agent':{'connected':False,'hardware_commands':False}}

class Target(BaseModel):
    x_mm: float=Field(ge=-10000,le=10000); y_mm: float=Field(ge=-10000,le=10000); z_mm: float=Field(ge=-10000,le=10000); timestamp: float
class Observation(BaseModel):
    wrist: tuple[float,float,float]
    confidence: float=Field(ge=0,le=1)
    clutch: bool=False
    gripper_closed: bool=False
    timestamp: float
class WorkspaceCalibration(BaseModel):
    image_corners: list[tuple[float,float]]
    table_corners_mm: list[tuple[float,float]]

class TableFrameCalibration(BaseModel):
    table_polygon: list[tuple[float,float]]
    origin_pixel: tuple[float,float]
    x_pixel: tuple[float,float]
    y_pixel: tuple[float,float]

class BinRegion(BaseModel):
    id: str=Field(min_length=1,max_length=48)
    colour: str | None=Field(default=None,max_length=24)
    image_polygon: list[tuple[float,float]]

class StudioSpatialTelemetry(BaseModel):
    schema_version: int
    sampled_at_utc: str
    source_timestamp_ms: float
    human_arm: dict
    g1_simulation: dict

def _all_numbers_finite(value):
    if isinstance(value,bool) or value is None or isinstance(value,str): return True
    if isinstance(value,(int,float)): return isfinite(float(value))
    if isinstance(value,list): return all(_all_numbers_finite(item) for item in value)
    if isinstance(value,dict): return all(isinstance(key,str) and _all_numbers_finite(item) for key,item in value.items())
    return False

def _build_spatial_snapshot(state, now=None):
    now=time.monotonic() if now is None else float(now)
    phone=state.get('phone') or {};camera=state.get('camera') or {}
    processed_at=camera.get('processed_monotonic')
    if processed_at is None: processed_at=phone.get('received_monotonic')
    phone_age=max(0.0,now-float(processed_at)) if isinstance(processed_at,(int,float)) and isfinite(float(processed_at)) else None
    phone_connected=bool(phone.get('connected'))
    phone_mode='OFFLINE' if not phone_connected else ('LIVE' if phone_age is not None and phone_age<=2.0 else 'STALE')
    studio=state.get('studio_telemetry') or {}
    studio_age=max(0.0,now-float(studio['received_monotonic'])) if isinstance(studio.get('received_monotonic'),(int,float)) else None
    studio_mode='LIVE' if studio_age is not None and studio_age<=2.0 else ('STALE' if studio_age is not None else 'OFFLINE')
    table=camera.get('table_frame') or {'valid':False,'state':'not_calibrated','frame':'operator_table','units':'m'}
    objects=[]
    for cube in state.get('cubes') or []:
        objects.append({
            'id':cube.get('id'),'class':cube.get('class'),'colour':cube.get('colour'),
            'confidence':cube.get('confidence'),'bbox_raw_px':cube.get('bbox'),'pixel_raw_px':cube.get('pixel'),
            'source_timestamp':{'value':cube.get('timestamp'),'clock':phone.get('timestamp_clock')},
            'positions':{
                'arkit_camera_surface_m':cube.get('camera_surface_arkit_m'),
                'arkit_world_surface_m':cube.get('world_region_m') or cube.get('world_surface_m'),
                'operator_table_surface_m':cube.get('table_position_m'),
                'planar_table_map_mm':cube.get('workspace_mm'),
            },
            'distances':{
                'camera_to_visible_surface_m':(float(cube['surface_distance_mm'])/1000.0 if isinstance(cube.get('surface_distance_mm'),(int,float)) else None),
                'camera_to_object_centre_m':None,
            },
            'dimensions':cube.get('dimensions'),'depth_quality':cube.get('depth_quality'),
            'visibility':cube.get('visibility'),
        })
    bins=[]
    for item in state.get('bins') or []:
        calibrated=item.get('calibrated_monotonic')
        calibration_age=max(0.0,now-float(calibrated)) if isinstance(calibrated,(int,float)) and isfinite(float(calibrated)) else None
        bins.append({**item,'coordinate_frame':'operator_table','calibration_age_s':calibration_age,
                     'stale':calibration_age is None or calibration_age>600.0})
    human=studio.get('human_arm')
    g1=studio.get('g1_simulation')
    if human is None: human={'state':'unavailable','reason':'Studio Human arm telemetry has not been received','coordinate_frame':None,'joints':{}}
    if g1 is None: g1={'state':'unavailable','reason':'Studio G1 simulation telemetry has not been received','coordinate_frame':None,'arms':{}}
    return {
        'schema_version':1,'published_at_utc':datetime.now(timezone.utc).isoformat(),
        'streams':{
            'iphone':{'mode':phone_mode,'frame_id':camera.get('frame_id',phone.get('frame_id')),
                'source_timestamp':{'value':phone.get('timestamp'),'clock':phone.get('timestamp_clock')},
                'age_s':phone_age,'depth_available':bool(phone.get('depth_available')),
                'intrinsics_available':bool(camera.get('intrinsics_available')),
                'camera_pose_available':bool(camera.get('camera_pose_available'))},
            'studio':{'mode':studio_mode,'sampled_at_utc':studio.get('sampled_at_utc'),
                'source_timestamp_ms':studio.get('source_timestamp_ms'),'source_clock':'browser_performance_monotonic_ms',
                'age_s':studio_age},
        },
        'frames':{
            'arkit_camera':{'units':'m','axes':'ARKit camera: +X image-right, +Y up, -Z forward'},
            'arkit_world':{'units':'m','axes':'ARKit world; independent of camera and table'},
            'operator_table':table,
            'robot_base':{'state':'unavailable','reason':'no calibrated robot-base transform is available'},
        },
        'cubes':objects,'bins':bins,
        'human_arm':human,'g1_simulation':g1,
    }

def publish():
    latest['teleop_enabled']=safety.enabled;latest['estop']=safety.estopped
    snapshot=json.loads(json.dumps(latest))
    snapshot['spatial']=_build_spatial_snapshot(snapshot)
    return snapshot

@app.post('/api/studio/spatial-telemetry')
def studio_spatial_telemetry(payload: StudioSpatialTelemetry):
    if payload.schema_version!=1: raise HTTPException(422,'unsupported Studio spatial telemetry schema')
    if not isfinite(payload.source_timestamp_ms) or payload.source_timestamp_ms<0:
        raise HTTPException(422,'Studio source timestamp must be a finite monotonic millisecond value')
    if len(json.dumps(payload.model_dump(),separators=(',',':')))>32768:
        raise HTTPException(413,'Studio spatial telemetry is too large')
    if not _all_numbers_finite(payload.model_dump()):
        raise HTTPException(422,'Studio spatial telemetry must contain finite numeric values')
    try: datetime.fromisoformat(payload.sampled_at_utc.replace('Z','+00:00'))
    except (AttributeError,ValueError): raise HTTPException(422,'sampled_at_utc must be an ISO timestamp')
    latest['studio_telemetry']={**payload.model_dump(),'received_monotonic':time.monotonic()}
    return {'accepted':True,'schema_version':1}

@app.get('/api/status')
def status(): return publish()
@app.get('/api/profile')
def profile():
    try: return load_profile(ROOT/'profiles'/'acrylic_arm.yaml')
    except (OSError,ValueError) as exc: raise HTTPException(500,str(exc))
@app.post('/api/teleop/enable')
def enable():
    if safety.estopped: raise HTTPException(409,'emergency stop is latched')
    teleop.hold()  # require a fresh hand anchor after every explicit enable
    safety.enabled=True;latest['movement_state']='enabled · waiting for valid tracking';return publish()
@app.post('/api/teleop/hold')
def hold(): safety.enabled=False;teleop.hold();latest['movement_state']='held';return publish()
@app.post('/api/estop')
def estop(): safety.estopped=True;safety.enabled=False;teleop.hold();latest['movement_state']='estopped';return publish()
@app.post('/api/teleop/observation')
def observation(obs: Observation):
    if safety.estopped or not safety.enabled: return {'accepted':False,'reason':'operator disabled','state':publish()}
    if not safety.accept_target(enabled=safety.enabled,estopped=safety.estopped,timestamp=obs.timestamp):
        return {'accepted':False,'reason':'stale or out-of-order observation','state':publish()}
    current=latest['target_mm'] or [150.0,0.0,100.0]
    try: result=teleop.update(TeleopObservation(obs.wrist,obs.confidence,obs.clutch,obs.gripper_closed,obs.timestamp),current)
    except ValueError as exc: raise HTTPException(422,str(exc))
    if result['accepted']:
        try: move=simulation.move_cartesian(tuple(result['target_mm']))
        except UnreachableTarget:
            latest['tracking']={'state':'unreachable_simulation_target','confidence':obs.confidence}
            latest['movement_state']='held · target unreachable in simulation model'
            return {'accepted':False,'reason':'unreachable_simulation_target','state':publish()}
        latest['commanded_joints_deg']=list(move.joint_angles_deg)
        latest['simulated_end_effector_mm']=list(move.end_effector_mm)
    latest['tracking']={'state':'tracking' if result['accepted'] else result['reason'],'confidence':obs.confidence}
    if result['accepted']: latest['target_mm']=list(result['target_mm'])
    latest['movement_state']='simulated target updated' if result['accepted'] else 'held · '+result['reason']
    latest['gripper_requested_closed']=result['gripper_closed']
    return {'accepted':result['accepted'],'result':result,'state':publish()}
@app.post('/api/teleop/target')
def target(command: Target):
    accepted=safety.accept_target(enabled=safety.enabled,estopped=safety.estopped,timestamp=command.timestamp)
    if accepted:
        try: move=simulation.move_cartesian((command.x_mm,command.y_mm,command.z_mm))
        except UnreachableTarget: return {'accepted':False,'reason':'unreachable_simulation_target','state':publish()}
        latest['target_mm']=[command.x_mm,command.y_mm,command.z_mm]
        latest['commanded_joints_deg']=list(move.joint_angles_deg)
        latest['simulated_end_effector_mm']=list(move.end_effector_mm)
        latest['movement_state']=f'simulated motion · {move.trajectory_points} trajectory points'
    return {'accepted':accepted,'state':publish()}
@app.post('/api/vision/calibrate')
def calibrate_workspace(req: WorkspaceCalibration):
    try:
        with vision_lock: vision.calibrate(req.image_corners,req.table_corners_mm)
    except (ValueError,TypeError) as exc: raise HTTPException(422,str(exc))
    latest['camera']['calibrated']=True
    latest['camera']['workspace_image_corners_px']=req.image_corners
    latest['camera']['workspace_table_corners_mm']=req.table_corners_mm
    return {'calibrated':True,'coordinate_units':'mm'}

def _current_rgbd_or_error():
    if latest_rgbd is None:
        raise HTTPException(409,'no decoded iPhone RGB-D frame is available')
    if time.monotonic()-latest_rgbd['received_monotonic']>2.0:
        raise HTTPException(409,'latest RGB-D frame is stale; wait for a new iPhone frame')
    metadata=latest_rgbd['metadata']
    if metadata.get('tracking')!='Normal':
        raise HTTPException(409,'ARKit tracking is not Normal; calibration and localization are unavailable')
    if latest_rgbd['depth_m'] is None:
        raise HTTPException(409,'metric depth is unavailable in the latest frame')
    if not metadata.get('intrinsics') or not metadata.get('T_world_camera'):
        raise HTTPException(409,'camera intrinsics or pose are unavailable')
    return latest_rgbd

def _table_calibration_status(tracking, active_frame='current'):
    if active_frame=='current':
        with spatial_lock:
            active_frame=table_frame
    if active_frame is None:
        return {'valid':False,'state':'not_calibrated','frame':'operator_table','units':'m'}
    return active_frame.as_dict(tracking_normal=tracking=='Normal')

@app.post('/api/vision/table-frame')
def calibrate_table_frame_route(req: TableFrameCalibration):
    global table_frame, bin_regions
    if len(req.table_polygon)<4:
        raise HTTPException(422,'select at least four points around the visible tabletop')
    current=_current_rgbd_or_error();metadata=current['metadata']
    try:
        candidate=calibrate_table_frame(current['depth_m'],current['depth_confidence'],metadata['intrinsics'],
            metadata['T_world_camera'],(metadata['height'],metadata['width']),req.table_polygon,
            req.origin_pixel,req.x_pixel,req.y_pixel,source_timestamp=metadata.get('timestamp'))
    except (ValueError,KeyError,TypeError) as exc:
        raise HTTPException(422,str(exc))
    with spatial_lock:
        table_frame=candidate
        bin_regions={};latest['bins']=[]
    latest['camera']['table_frame']=_table_calibration_status(metadata.get('tracking'),candidate)
    return {'calibration':latest['camera']['table_frame'],'bins_cleared':True}

@app.delete('/api/vision/table-frame')
def clear_table_frame():
    global table_frame, bin_regions
    with spatial_lock:
        table_frame=None;bin_regions={};latest['bins']=[]
    latest['camera']['table_frame']=_table_calibration_status(latest.get('phone',{}).get('tracking'),None)
    return {'calibration':latest['camera']['table_frame']}

@app.post('/api/vision/bins')
def calibrate_bin(req: BinRegion):
    current=_current_rgbd_or_error()
    with spatial_lock:
        active_frame=table_frame
    if active_frame is None or not active_frame.valid(tracking_normal=True):
        raise HTTPException(409,'valid table-frame calibration is required before bin localization')
    bin_id=req.id.strip()
    if not bin_id:
        raise HTTPException(422,'bin id must not be blank')
    metadata=current['metadata']
    try:
        region=localize_rgb_region(current['depth_m'],current['depth_confidence'],metadata['intrinsics'],
            metadata['T_world_camera'],(metadata['height'],metadata['width']),req.image_polygon,active_frame)
    except (ValueError,KeyError,TypeError) as exc:
        raise HTTPException(422,str(exc))
    if region.get('table_position_m') is None or region['depth_quality']['valid_samples']<12:
        raise HTTPException(422,'bin region has insufficient valid table-frame depth')
    confidence=float(min(table_frame.confidence,region['depth_quality']['coverage']))
    saved={'id':bin_id,'colour':req.colour.lower().strip() if req.colour and req.colour.strip() else None,
        'image_polygon':[[float(x),float(y)] for x,y in req.image_polygon],
        'world_position_m':region['world_position_m'],'table_position_m':region['table_position_m'],
        'dimensions':region['dimensions'],'confidence':confidence,'depth_quality':region['depth_quality'],
        'source_timestamp':metadata.get('timestamp'),'frame':'operator_table','units':'m',
        'calibrated_monotonic':time.monotonic()}
    with spatial_lock:
        if table_frame is not active_frame:
            raise HTTPException(409,'table frame changed while localizing this bin; retry with the current calibration')
        bin_regions[bin_id]=saved
        latest['bins']=[dict(item) for item in bin_regions.values()]
    return {'bin':saved}

@app.delete('/api/vision/bins/{bin_id}')
def remove_bin(bin_id: str):
    with spatial_lock:
        if bin_id not in bin_regions:
            raise HTTPException(404,'bin calibration was not found')
        del bin_regions[bin_id]
        latest['bins']=[dict(item) for item in bin_regions.values()]
    return {'bins':latest['bins']}
@app.post('/api/vision/frame')
async def vision_frame(request: Request):
    content_type=request.headers.get('content-type','')
    chunks=[];size=0
    async for chunk in request.stream():
        if not chunk: continue
        size+=len(chunk)
        if size>8*1024*1024+64*1024: raise HTTPException(413,'frame too large')
        chunks.append(chunk)
    body=b''.join(chunks)
    if content_type.startswith('multipart/form-data;'):
        # Parse browser FormData with the stdlib MIME parser, avoiding a runtime
        # import dependency just to accept a single image field.
        from email.parser import BytesParser
        from email.policy import default
        message=BytesParser(policy=default).parsebytes(b'Content-Type: '+content_type.encode()+b'\r\nMIME-Version: 1.0\r\n\r\n'+body)
        part=next((p for p in message.iter_parts() if p.get_param('name',header='content-disposition')=='file'),None)
        if part is None: raise HTTPException(400,'multipart field "file" is required')
        image_type=part.get_content_type();data=part.get_payload(decode=True) or b''
    else:
        image_type=content_type.split(';',1)[0]
        data=body
    if image_type not in ('image/jpeg','image/png','application/octet-stream'): raise HTTPException(415,'send JPEG or PNG image')
    if len(data)>8*1024*1024: raise HTTPException(413,'frame too large')
    try:
        import cv2, numpy as np
        frame=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError('invalid image')
        with vision_lock: result=vision.process(frame)
    except ValueError as exc: raise HTTPException(422,str(exc))
    latest['camera']={'state':'connected','width':result.width,'height':result.height,'calibrated':result.calibrated,'source':'browser/iPhone RGB'}
    latest['cubes']=result.cubes
    return {'width':result.width,'height':result.height,'markers':result.markers,'cubes':result.cubes,'calibrated':result.calibrated}
@app.post('/api/sorting/preview')
def preview(req: dict):
    # All poses and readiness are resolved from server-owned, current perception state.
    target=req.get('target') if isinstance(req.get('target'),dict) else {}
    cube_id=req.get('cube_id') or target.get('id')
    destination=req.get('destination_bin_id') or req.get('destination')
    cube=next((item for item in latest.get('cubes',[]) if item.get('id')==cube_id),None)
    with spatial_lock:
        current_bins=list(bin_regions.values())
        active_frame=table_frame
    target_bin=next((item for item in current_bins if item.get('id')==str(destination)),None) if destination is not None else None
    if target_bin is None and destination is not None:
        wanted=str(destination).lower().replace('-bin','')
        target_bin=next((item for item in current_bins if item.get('colour')==wanted),None)
    tracking=latest.get('phone',{}).get('tracking')=='Normal'
    calibration=_table_calibration_status(latest.get('phone',{}).get('tracking'),active_frame)
    frame_fresh=latest_rgbd is not None and time.monotonic()-latest_rgbd['received_monotonic']<=2.0
    if not frame_fresh:
        calibration['valid']=False;calibration['state']='sensor_frame_stale_or_missing'
    bin_stale=target_bin is not None and time.monotonic()-target_bin['calibrated_monotonic']>600.0
    if bin_stale:
        target_bin=None
    result=plan.inspect(cube,target_bin,table_calibrated=bool(calibration.get('valid')),
        frame_fresh=frame_fresh,tracking_normal=tracking,estopped=safety.estopped)
    if bin_stale:
        result['rejection_reasons'].insert(0,'Destination bin calibration is stale and must be captured again.')
    result['calibration']=calibration
    result['sequence']=['APPROACH','GRASP','LIFT','TRANSFER','RELEASE'] if result['state']=='PREVIEW_ONLY' else []
    return result
@app.post('/api/sorting/confirm')
def confirm():
    raise HTTPException(409,'physical sorting execution is not commissioned; preview only')
@app.get('/api/phone/stream')
async def phone_stream():
    async def frames():
        last_frame_id=0
        while True:
            frame_id=latest_phone_frame_id
            frame=latest_phone_jpeg
            if frame and frame_id!=last_frame_id:
                yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(frame)).encode()+b'\r\n\r\n'+frame+b'\r\n'
                last_frame_id=frame_id
            await asyncio.sleep(.02)
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',headers={'Cache-Control':'no-store, no-cache, must-revalidate','Pragma':'no-cache','X-Accel-Buffering':'no'})

@app.get('/api/phone/depth-stream')
async def phone_depth_stream():
    async def frames():
        last_frame_id=0;last_sent_at=0.0
        while True:
            frame_id=latest_phone_depth_frame_id
            frame=latest_phone_depth_jpeg
            now=time.monotonic()
            if frame and frame_id!=last_frame_id and now-last_sent_at>=0.2:
                yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(frame)).encode()+b'\r\n\r\n'+frame+b'\r\n'
                last_frame_id=frame_id;last_sent_at=now
            await asyncio.sleep(.08)
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',headers={'Cache-Control':'no-store, no-cache, must-revalidate','Pragma':'no-cache','X-Accel-Buffering':'no'})

def process_phone_frame(metadata, jpeg, depth_payload, *, include_depth=False, active_table_frame=None):
    depth_m,depth_confidence=decode_depth_payload(metadata,depth_payload)
    frame=decode_jpeg(jpeg)
    height,width=frame.shape[:2]
    display_frame=frame
    orientation='landscape-native'
    preview_jpeg=jpeg
    if height>width:
        # Canonicalize portrait sensor buffers for the landscape-mounted workcell
        # at the backend image boundary. Detection/depth continue using raw pixels.
        import cv2
        display_frame=cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
        encoded,preview=cv2.imencode('.jpg',display_frame,[int(cv2.IMWRITE_JPEG_QUALITY),95])
        if not encoded: raise ValueError('could not encode landscape phone preview')
        preview_jpeg=preview.tobytes()
        orientation='clockwise-90'
    intrinsics=metadata.get('intrinsics');transform=metadata.get('T_world_camera')
    use_depth=depth_m is not None and metadata.get('tracking')=='Normal'
    with vision_lock:
        valid_table=active_table_frame if active_table_frame is not None and active_table_frame.valid(tracking_normal=metadata.get('tracking')=='Normal') else None
        result=vision.process(frame,depth_m=depth_m if use_depth else None,
            depth_confidence=depth_confidence if use_depth else None,
            intrinsics=intrinsics if use_depth else None,T_world_camera=transform if use_depth else None,
            table_frame=valid_table,timestamp=metadata.get('timestamp'))
    display_height,display_width=display_frame.shape[:2]
    output=(result,use_depth,preview_jpeg,display_width,display_height,orientation)
    return output+(depth_m,depth_confidence) if include_depth else output

@app.websocket('/ws/phone')
async def phone_socket(ws: WebSocket):
    global latest_phone_jpeg,latest_phone_depth_jpeg,latest_phone_depth_info,latest_phone_depth_preview_at,latest_phone_depth_frame_id,latest_phone_frame_id,latest_rgbd,table_frame,bin_regions
    await ws.accept()
    if latest['phone'].get('connected'):
        await ws.send_text(json.dumps({'type':'error','message':'an iPhone sensor is already connected'}))
        await ws.close(code=1008,reason='phone sensor already connected')
        return
    await ws.send_text(json.dumps({'type':'ready','protocol':'H2R1','version':1}))
    latest['phone']={'connected':True,'handshake':'H2R1'}
    pending_frame=None
    frame_ready=asyncio.Event()

    async def process_latest_frame():
        global latest_phone_jpeg,latest_phone_depth_jpeg,latest_phone_depth_info,latest_phone_depth_preview_at,latest_phone_depth_frame_id,latest_phone_frame_id,latest_rgbd
        nonlocal pending_frame
        while True:
            await frame_ready.wait()
            frame_data=pending_frame
            pending_frame=None
            frame_ready.clear()
            if frame_data is None:
                continue
            try:
                metadata,jpeg,depth_payload=frame_data
                process_started=time.perf_counter()
                with spatial_lock:
                    active_table_frame=table_frame
                processed=await asyncio.to_thread(process_phone_frame,metadata,jpeg,depth_payload,
                    include_depth=True,active_table_frame=active_table_frame)
                result,use_depth,preview_jpeg,display_width,display_height,orientation,depth_m,depth_confidence=processed
                process_ms=(time.perf_counter()-process_started)*1000
                # Publish this completed sensor frame even if another frame arrived
                # while it was being processed. The pending slot already contains
                # only the newest frame; dropping every completed frame under load
                # can starve the RGB MJPEG stream entirely.
                next_depth_jpeg=latest_phone_depth_jpeg
                next_depth_info=latest_phone_depth_info
                next_depth_preview_at=latest_phone_depth_preview_at
                next_depth_frame_id=latest_phone_depth_frame_id
                if depth_m is not None:
                    now=time.monotonic()
                    if now-latest_phone_depth_preview_at>=0.2:
                        depth_preview,depth_info=await asyncio.to_thread(colorize_depth_jpeg,depth_m,depth_confidence)
                        with spatial_lock:
                            if table_frame is not active_table_frame:
                                continue
                        next_depth_jpeg=depth_preview or b''
                        next_depth_info=depth_info
                        next_depth_preview_at=now
                        next_depth_frame_id+=1
                else:
                    next_depth_jpeg=b''
                    next_depth_info={'available':False,'valid_pixels':0,'range_m':None,'confidence_counts':None}
                    next_depth_frame_id+=1
                latest_phone_frame_id+=1
                # Publish bytes only after awaited work, together with their IDs.
                latest_phone_jpeg=preview_jpeg
                latest_phone_depth_jpeg=next_depth_jpeg
                latest_phone_depth_info=next_depth_info
                latest_phone_depth_preview_at=next_depth_preview_at
                latest_phone_depth_frame_id=next_depth_frame_id
                latest['camera']={'state':'connected','width':result.width,'height':result.height,
                    'display_width':display_width,'display_height':display_height,'display_orientation':orientation,
                    'calibrated':result.calibrated,'source':'iPhone ARKit',
                    'frame_id':latest_phone_frame_id,'timestamp':metadata.get('timestamp'),
                    'timestamp_clock':metadata.get('timestamp_clock','ar_session_monotonic_seconds'),
                    'processed_monotonic':time.monotonic(),
                    'intrinsics_available':bool(metadata.get('intrinsics')),
                    'camera_pose_available':bool(metadata.get('T_world_camera')),
                    'table_frame':_table_calibration_status(metadata.get('tracking'),active_table_frame)}
                latest['cubes']=result.cubes
                now=time.monotonic()
                with spatial_lock:
                    if table_frame is not active_table_frame:
                        continue
                    current_bins=list(bin_regions.values())
                latest['bins']=[dict(item) for item in current_bins
                    if active_table_frame is not None and active_table_frame.valid(tracking_normal=metadata.get('tracking')=='Normal',now=now)
                    and now-item['calibrated_monotonic']<=600.0]
                latest_rgbd={'metadata':metadata,'depth_m':depth_m,'depth_confidence':depth_confidence,
                    'received_monotonic':now,'frame_id':latest_phone_frame_id}
                phone_state=latest['phone']
                if phone_state.get('connected'):
                    phone_state['depth_used']=use_depth
                    phone_state['depth_preview']=latest_phone_depth_info
                    phone_state['depth_preview_frame_id']=latest_phone_depth_frame_id
                    phone_state['vision_processing_ms']=round(process_ms,2)
                    phone_state['frame_id']=latest_phone_frame_id
            except Exception as exc:
                if latest['phone'].get('connected'):
                    latest['phone']['processing_error']=str(exc)

    frame_task=asyncio.create_task(process_latest_frame())
    frame_times=deque(maxlen=60)
    connection_frame_count=0
    try:
        while True:
            packet=await ws.receive_bytes()
            try:
                metadata,jpeg,depth_payload=decode_packet(packet)
                connection_frame_count+=1
                arrival=time.monotonic()
                frame_times.append(arrival)
                fps=(len(frame_times)-1)/(frame_times[-1]-frame_times[0]) if len(frame_times)>1 and frame_times[-1]>frame_times[0] else 0.0
                latest['phone']={'connected':True,'handshake':'H2R1','frame_id':latest_phone_frame_id,'frames_received':connection_frame_count,
                    'fps':round(fps,1),'timestamp':metadata.get('timestamp'),
                    'timestamp_clock':metadata.get('timestamp_clock','ar_session_monotonic_seconds'),'tracking':metadata.get('tracking'),
                    'rgb_width':metadata.get('width'),'rgb_height':metadata.get('height'),
                    'depth_available':metadata.get('depth_available',False),'depth_used':False,
                    'depth_width':metadata.get('depth_width',0),'depth_height':metadata.get('depth_height',0),
                    'confidence_length':metadata.get('confidence_length',0),'depth_bytes':len(depth_payload),
                    'received_monotonic':arrival}
                pending_frame=(metadata,jpeg,depth_payload)
                frame_ready.set()
            except (ValueError,KeyError,TypeError) as exc:
                await ws.send_text(json.dumps({'type':'error','message':str(exc)}))
    except WebSocketDisconnect: pass
    finally:
        frame_task.cancel()
        latest['phone']={'connected':False}
        latest_phone_jpeg=b''
        latest_phone_depth_jpeg=b''
        latest_phone_depth_info={'available':False}
        latest_phone_depth_preview_at=0.0
        latest_phone_depth_frame_id=0
        latest_phone_frame_id+=1
        latest_rgbd=None
        with spatial_lock:
            table_frame=None
            bin_regions={}
        latest['cubes']=[]
        latest['bins']=[]
        latest['camera']={'state':'disconnected','table_frame':_table_calibration_status(None)}
@app.websocket('/ws/agent')
async def agent_socket(ws: WebSocket):
    await ws.accept();latest['agent']={'connected':True,'hardware_commands':False,'mode':'simulated'}
    await ws.send_text(json.dumps({'type':'ready','protocol':'H2R-AGENT/1','hardware_commands':False}))
    try:
        while True:
            raw=await ws.receive_text()
            if len(raw)>8192:
                await ws.send_text(json.dumps({'type':'error','message':'agent message too large'}));continue
            try: message=json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({'type':'error','message':'invalid JSON'}));continue
            if not isinstance(message,dict) or message.get('protocol')!='H2R-AGENT/1':
                await ws.send_text(json.dumps({'type':'error','message':'unsupported Pi agent protocol'}));continue
            if message.get('type')=='hello':
                latest['agent'].update({'name':message.get('agent','unknown'),'mode':'simulated'})
                await ws.send_text(json.dumps({'type':'ack','hardware_commands':False}))
            elif message.get('type')=='status':
                latest['agent'].update({'connected':True,'mode':'simulated','hardware_detected':bool(message.get('hardware_detected',False)),
                    'calibration_complete':False,'motors_enabled':False,'last_seen':message.get('timestamp'),'hardware_commands':False})
            else:
                await ws.send_text(json.dumps({'type':'error','message':'only hello and status messages are accepted; actuator commands are disabled'}))
    except WebSocketDisconnect: pass
    finally: latest['agent']={'connected':False,'hardware_commands':False,'mode':'simulated'}
@app.websocket('/ws')
async def websocket(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_text(json.dumps(publish()));await asyncio.sleep(.1)
    except WebSocketDisconnect: pass
