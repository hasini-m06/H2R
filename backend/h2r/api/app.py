from pathlib import Path
import asyncio, json, time
from collections import deque
from threading import Lock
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
from h2r.phone_protocol import decode_packet, decode_depth_payload

ROOT=Path(__file__).resolve().parents[3]
app=FastAPI(title='H2R Robotics API',version='0.3.0')
app.add_middleware(CORSMiddleware,allow_origins=['app://code-red','http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['GET','POST'],allow_headers=['*'])
safety=SafetyState(); plan=SortPlan(); teleop=TeleopPipeline(); vision=CubeVision(); vision_lock=Lock(); simulation=SimulatedArm(); latest_phone_jpeg=b''; latest_phone_frame_id=0
latest={'mode':'simulated','hardware_enabled':False,'teleop_enabled':False,'estop':False,'calibration_complete':False,'movement_state':'held','target_mm':None,'commanded_joints_deg':list(simulation.joints),'simulated_end_effector_mm':[150.0,0.0,100.0],'tracking':{'state':'unavailable','confidence':0.0},'camera':{'state':'disconnected'},'cubes':[],'phone':{'connected':False},'agent':{'connected':False,'hardware_commands':False}}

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

def publish():
    latest['teleop_enabled']=safety.enabled;latest['estop']=safety.estopped
    return json.loads(json.dumps(latest))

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
    # Calibration and safety are server-owned. Never trust client-supplied booleans.
    target=req.get('target',{})
    camera_calibrated=bool(latest['camera'].get('calibrated',False))
    robot_calibrated=False  # remains false until measured arm geometry and servo commissioning are saved
    try: return plan.prepare(target,req.get('destination'),camera_calibrated,robot_calibrated,safety.enabled and not safety.estopped,False)
    except ValueError as exc: raise HTTPException(409,str(exc))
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
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame')

def process_phone_frame(metadata, jpeg, depth_payload):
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
        result=vision.process(frame,depth_m=depth_m if use_depth else None,
            depth_confidence=depth_confidence if use_depth else None,
            intrinsics=intrinsics if use_depth else None,T_world_camera=transform if use_depth else None)
    display_height,display_width=display_frame.shape[:2]
    return result,use_depth,preview_jpeg,display_width,display_height,orientation

@app.websocket('/ws/phone')
async def phone_socket(ws: WebSocket):
    global latest_phone_jpeg,latest_phone_frame_id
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
        global latest_phone_jpeg,latest_phone_frame_id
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
                result,use_depth,preview_jpeg,display_width,display_height,orientation=await asyncio.to_thread(process_phone_frame,metadata,jpeg,depth_payload)
                process_ms=(time.perf_counter()-process_started)*1000
                # If a newer frame arrived during processing, discard this result and
                # immediately process the newest frame instead of publishing stale detections.
                if pending_frame is not None:
                    continue
                latest_phone_jpeg=preview_jpeg
                latest_phone_frame_id+=1
                latest['camera']={'state':'connected','width':result.width,'height':result.height,
                    'display_width':display_width,'display_height':display_height,'display_orientation':orientation,
                    'calibrated':result.calibrated,'source':'iPhone ARKit'}
                latest['cubes']=result.cubes
                phone_state=latest['phone']
                if phone_state.get('connected'):
                    phone_state['depth_used']=use_depth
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
                    'fps':round(fps,1),'timestamp':metadata.get('timestamp'),'tracking':metadata.get('tracking'),
                    'rgb_width':metadata.get('width'),'rgb_height':metadata.get('height'),
                    'depth_available':metadata.get('depth_available',False),'depth_used':False,
                    'depth_width':metadata.get('depth_width',0),'depth_height':metadata.get('depth_height',0),
                    'confidence_length':metadata.get('confidence_length',0),'depth_bytes':len(depth_payload)}
                pending_frame=(metadata,jpeg,depth_payload)
                frame_ready.set()
            except (ValueError,KeyError,TypeError) as exc:
                await ws.send_text(json.dumps({'type':'error','message':str(exc)}))
    except WebSocketDisconnect: pass
    finally:
        frame_task.cancel()
        latest['phone']={'connected':False}
        latest_phone_jpeg=b''
        latest_phone_frame_id+=1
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
