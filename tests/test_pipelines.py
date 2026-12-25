import time
import numpy as np
import pytest
from h2r.teleop.pipeline import TeleopPipeline, TeleopObservation
from h2r.vision.pipeline import CubeVision
from h2r.phone_protocol import encode_packet, decode_packet, validate_depth_payload, decode_depth_payload

def test_teleop_pipeline_clutch_and_workspace():
    p=TeleopPipeline(workspace=((0,300),(-180,180),(0,250)))
    first=p.update(TeleopObservation((0,0,0),.9,False,timestamp=1),(100,0,100))
    assert first['accepted'] and first['target_mm']==pytest.approx((100,0,100))
    second=p.update(TeleopObservation((.1,.1,.1),.9,False,timestamp=2),(100,0,100))
    assert all(0<=v<=300 if i==0 else (-180<=v<=180 if i==1 else 0<=v<=250) for i,v in enumerate(second['target_mm']))

def test_teleop_low_confidence_holds_and_rejects_time_reversal():
    p=TeleopPipeline();p.update(TeleopObservation((0,0,0),.9,False,timestamp=1),(100,0,100))
    out=p.update(TeleopObservation((.5,.5,.5),.1,False,timestamp=2),(100,0,100))
    assert not out['accepted'] and out['target_mm']==(100,0,100)
    with pytest.raises(ValueError): p.update(TeleopObservation((0,0,0),.9,False,timestamp=2),(100,0,100))

def test_phone_packet_roundtrip_with_depth():
    meta={'timestamp':1.25,'depth_available':True};rgb=b'jpeg-bytes';depth=b'float-depth-and-confidence'
    decoded,jpeg,depth_out=decode_packet(encode_packet(meta,rgb,depth))
    assert decoded['timestamp']==1.25 and jpeg==rgb and depth_out==depth

def test_phone_packet_rejects_bad_header():
    with pytest.raises(ValueError): decode_packet(b'bad')

def test_cube_vision_requires_valid_frame():
    with pytest.raises(ValueError): CubeVision().process(None)

def test_cube_vision_processes_frame_without_calibration():
    frame=np.zeros((120,160,3),dtype=np.uint8)
    result=CubeVision().process(frame)
    assert result.width==160 and result.height==120 and not result.calibrated

def test_forward_inverse_kinematics_roundtrip():
    from h2r.robot.model import ArmGeometry, JointLimit, forward_kinematics, inverse_kinematics
    geometry=ArmGeometry(100,100,40)
    limits=tuple(JointLimit(-180,180) for _ in range(4))
    joints=(20.0,25.0,70.0,-35.0)
    xyz=forward_kinematics(joints,geometry)
    solved=inverse_kinematics(*xyz,tool_pitch_deg=joints[1]+joints[2]+joints[3],geometry=geometry,limits=limits)
    assert forward_kinematics(solved,geometry)==pytest.approx(xyz,abs=1e-5)

def test_cube_detector_finds_synthetic_red_square():
    frame=np.zeros((240,320,3),dtype=np.uint8)
    # OpenCV BGR pure red; HSV threshold defaults include hue near zero.
    import cv2
    cv2.rectangle(frame,(100,80),(150,130),(0,0,255),-1)
    result=CubeVision(min_area=200).process(frame)
    assert len(result.cubes)==1
    assert result.cubes[0]['colour']=='red'
    assert result.cubes[0]['pixel']==pytest.approx([125,105],abs=1)
    assert result.cubes[0]['bbox']==[100,80,51,51]

def test_cube_detector_converts_full_resolution_frame_to_hsv_once(monkeypatch):
    import cv2
    from h2r.vision import workspace
    frame=np.zeros((1440,1920,3),dtype=np.uint8)
    cv2.rectangle(frame,(400,300),(520,420),(0,0,255),-1)
    original=workspace.cv2.cvtColor
    calls=[]
    def counted(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(workspace.cv2,'cvtColor',counted)
    detections=workspace.detect_cubes(frame,{
        'red':([0,100,70],[12,255,255]),
        'green':([38,65,55],[88,255,255]),
        'blue':([90,75,55],[135,255,255]),
        'yellow':([18,90,80],[38,255,255]),
    },min_area=350)
    assert len(calls)==1
    assert len(detections)==1 and detections[0]['colour']=='red'

def test_workspace_calibration_rejects_degenerate_corners():
    from h2r.vision.workspace import WorkspaceMap
    with pytest.raises(ValueError): WorkspaceMap([[0,0],[1,0],[2,0],[3,0]],[[0,0],[1,0],[2,0],[3,0]])

def test_cube_ids_stable_and_calibration_rejects_outside():
    import cv2
    vision=CubeVision(min_area=200)
    vision.calibrate([[0,0],[200,0],[200,200],[0,200]],[[0,0],[200,0],[200,200],[0,200]])
    frame=np.zeros((240,240,3),dtype=np.uint8);cv2.rectangle(frame,(50,50),(100,100),(0,0,255),-1)
    first=vision.process(frame).cubes[0]
    moved=np.zeros_like(frame);cv2.rectangle(moved,(54,53),(104,103),(0,0,255),-1)
    second=vision.process(moved).cubes[0]
    assert first['id']==second['id']
    outside=np.zeros_like(frame);cv2.rectangle(outside,(210,50),(235,90),(0,0,255),-1)
    assert vision.process(outside).cubes==[]

def test_cube_depth_localization_uses_confident_aligned_depth():
    frame=np.zeros((120,160,3),dtype=np.uint8)
    import cv2
    cv2.rectangle(frame,(60,40),(100,80),(0,0,255),-1)
    depth=np.ones((60,80),dtype=np.float32);confidence=np.full((60,80),2,dtype=np.uint8)
    result=CubeVision(min_area=200).process(frame,depth_m=depth,depth_confidence=confidence,
        intrinsics=(100.,100.,80.,60.),T_world_camera=np.eye(4))
    point=result.cubes[0]['world_surface_m']
    assert point==pytest.approx({'x_m':0.0,'y_m':0.0,'z_m':-1.0})
    confidence[:]=0
    assert CubeVision(min_area=200).process(frame,depth_m=depth,depth_confidence=confidence,
        intrinsics=(100.,100.,80.,60.),T_world_camera=np.eye(4)).cubes[0]['world_surface_m'] is None

def test_phone_packet_rejects_invalid_metadata():
    import struct
    bad_json=b'H2R1'+struct.pack('!I',1)+b'{' + b'x'
    with pytest.raises(ValueError): decode_packet(bad_json)
    bad=b'H2R1'+struct.pack('!I',1)+b'\xff'+b'x'
    with pytest.raises(ValueError): decode_packet(bad)

def test_depth_payload_dimensions_are_checked():
    import numpy as np
    values=np.array([[1,2],[3,4]],dtype='<f4').tobytes();confidence=bytes([2,1,2,0]);payload=values+confidence
    meta={'version':1,'depth_width':2,'depth_height':2,'depth_format':'float32_meters_little_endian','depth_values_length':len(values),'confidence_width':2,'confidence_height':2,'confidence_format':'uint8','confidence_length':4,'depth_available':True}
    validate_depth_payload(meta,payload)
    decoded,conf=decode_depth_payload(meta,payload)
    assert decoded.tolist()==[[1,2],[3,4]] and conf.tolist()==[[2,1],[2,0]]
    with pytest.raises(ValueError): validate_depth_payload(meta,payload[:-1])

def test_h2r1_app_handshake_and_phone_frame_route():
    from fastapi.testclient import TestClient
    import cv2
    from h2r.api.app import app
    image=np.zeros((40,48,3),dtype=np.uint8);ok,jpeg=cv2.imencode('.jpg',image);assert ok
    from h2r.api.app import latest
    metadata={'version':1,'depth_available':False,'depth_format':'none','depth_values_length':0,'confidence_length':0,
        'tracking':'Normal','width':48,'height':40,'intrinsics':[40,40,24,20],'T_world_camera':np.eye(4).tolist()}
    with TestClient(app).websocket_connect('/ws/phone') as ws:
        ready=ws.receive_json()
        assert ready=={'type':'ready','protocol':'H2R1','version':1}
        ws.send_bytes(encode_packet(metadata,jpeg.tobytes()))
        time.sleep(.1)
        assert latest['camera']['display_orientation']=='landscape-native'
        assert latest['camera']['display_width']==48 and latest['camera']['display_height']==40

def test_code_red_app_origin_can_read_h2r_api():
    from fastapi.testclient import TestClient
    from h2r.api.app import app
    response=TestClient(app).options('/api/status',headers={
        'Origin':'app://code-red','Access-Control-Request-Method':'GET'})
    assert response.headers['access-control-allow-origin']=='app://code-red'

def test_phone_mjpeg_stream_emits_only_new_frames():
    import asyncio
    from h2r.api import app as api

    async def exercise():
        old_jpeg,old_id=api.latest_phone_jpeg,api.latest_phone_frame_id
        api.latest_phone_jpeg=b'jpeg-one';api.latest_phone_frame_id=old_id+1
        response=await api.phone_stream()
        iterator=response.body_iterator
        try:
            first=await asyncio.wait_for(anext(iterator),timeout=1)
            assert b'jpeg-one' in first
            waiting=asyncio.create_task(anext(iterator))
            await asyncio.sleep(.07)
            assert not waiting.done(), 'unchanged frames must not be retransmitted'
            api.latest_phone_jpeg=b'jpeg-latest';api.latest_phone_frame_id+=1
            second=await asyncio.wait_for(waiting,timeout=1)
            assert b'jpeg-latest' in second
        finally:
            await iterator.aclose()
            api.latest_phone_jpeg,api.latest_phone_frame_id=old_jpeg,old_id

    asyncio.run(exercise())

def test_portrait_phone_rgb_preview_is_rotated_landscape_without_rotating_depth_coordinates():
    import cv2
    from h2r.api.app import process_phone_frame

    raw=np.zeros((40,30,3),dtype=np.uint8)
    raw[4:36,1:29]=(0,0,255)
    ok,jpeg=cv2.imencode('.jpg',raw)
    assert ok
    depth=np.full((20,15),1.0,dtype='<f4')
    confidence=np.full((20,15),2,dtype=np.uint8)
    payload=depth.tobytes()+confidence.tobytes()
    metadata={'depth_available':True,'depth_format':'float32_meters_little_endian','depth_width':15,'depth_height':20,
        'depth_values_length':depth.nbytes,'confidence_width':15,'confidence_height':20,'confidence_format':'uint8',
        'confidence_length':confidence.size,'tracking':'Normal','width':30,'height':40,
        'intrinsics':[30.0,30.0,15.0,20.0],'T_world_camera':np.eye(4).tolist()}
    result,use_depth,preview,width,height,orientation=process_phone_frame(metadata,jpeg.tobytes(),payload)
    displayed=cv2.imdecode(np.frombuffer(preview,dtype=np.uint8),cv2.IMREAD_COLOR)
    assert result.width==30 and result.height==40
    assert use_depth and orientation=='clockwise-90'
    assert result.cubes and result.cubes[0]['world_surface_m'] is not None
    assert (width,height)==(40,30) and displayed.shape[:2]==(30,40)

def test_pi_agent_is_status_only():
    from fastapi.testclient import TestClient
    from h2r.api.app import app,latest
    previous=latest.get('agent')
    try:
        with TestClient(app).websocket_connect('/ws/agent') as ws:
            ready=ws.receive_json()
            assert ready['protocol']=='H2R-AGENT/1' and ready['hardware_commands'] is False
            ws.send_json({'type':'hello','protocol':'H2R-AGENT/1','agent':'raspberry-pi','mode':'simulated'})
            assert ws.receive_json()['hardware_commands'] is False
            ws.send_json({'type':'command','protocol':'H2R-AGENT/1','positions_deg':[90]*5})
            assert 'actuator commands are disabled' in ws.receive_json()['message']
    finally:
        if previous is None: latest.pop('agent',None)
        else: latest['agent']=previous

def test_api_safety_and_profile():
    import copy
    from fastapi.testclient import TestClient
    from h2r.api.app import app, safety, latest, vision
    was_enabled,was_estopped=safety.enabled,safety.estopped
    old_latest=copy.deepcopy(latest)
    old_workspace=vision.workspace;old_polygon=vision.table_polygon
    try:
        safety.enabled=False;safety.estopped=False
        client=TestClient(app)
        assert client.get('/api/status').status_code==200
        assert client.get('/api/profile').status_code==200
        from h2r.api.app import vision
        vision._tracks={};vision._next_id=1
        assert client.post('/api/vision/calibrate',json={'image_corners':[[0,0],[100,0],[100,80],[0,80]],'table_corners_mm':[[0,0],[200,0],[200,160],[0,160]]}).status_code==200
        image=np.zeros((80,100,3),dtype=np.uint8);__import__('cv2').rectangle(image,(35,25),(55,45),(0,0,255),-1)
        ok,encoded=__import__('cv2').imencode('.jpg',image)
        frame_response=client.post('/api/vision/frame',files={'file':('frame.jpg',encoded.tobytes(),'image/jpeg')})
        assert ok and frame_response.status_code==200
        assert frame_response.json()['cubes'][0]['workspace_mm'] is not None
        assert client.post('/api/teleop/observation',json={'wrist':[0,0,0],'confidence':.9,'timestamp':time.time()}).json()['accepted'] is False
        assert client.post('/api/teleop/enable').status_code==200
        accepted=client.post('/api/teleop/observation',json={'wrist':[0,0,0],'confidence':.9,'timestamp':time.time()}).json()
        assert accepted['accepted'] is True
        assert client.post('/api/teleop/hold').json()['teleop_enabled'] is False
        assert client.post('/api/estop').json()['estop'] is True
        assert client.post('/api/teleop/enable').status_code==409
    finally:
        safety.enabled,safety.estopped=was_enabled,was_estopped
        latest.clear();latest.update(old_latest)
        vision.workspace=old_workspace;vision.table_polygon=old_polygon
