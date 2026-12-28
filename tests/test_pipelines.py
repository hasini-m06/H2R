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

def test_spatial_status_keeps_source_frames_timestamps_and_staleness_separate():
    from h2r.api.app import _build_spatial_snapshot
    state={
        'phone':{'connected':True,'frame_id':12,'timestamp':42.25,'timestamp_clock':'ar_session_monotonic_seconds','depth_available':True,'received_monotonic':5.0},
        'camera':{'processed_monotonic':5.1,'intrinsics_available':True,'camera_pose_available':True,
                  'table_frame':{'valid':True,'frame':'operator_table','units':'m'}},
        'cubes':[{'id':'cube-1','class':'cube','colour':'red','confidence':0.9,'bbox':[10,20,30,40],
                  'timestamp':42.25,'camera_surface_arkit_m':{'x':0.1,'y':0.2,'z':-0.8},
                  'world_region_m':{'x':1.1,'y':0.2,'z':-0.8},'table_position_m':{'x':0.1,'y':0.2,'z':0.03},
                  'surface_distance_mm':830,'camera_center_distance_mm':None,
                  'dimensions':{'status':'partial_surface_estimate'}}],
        'bins':[{'id':'red-bin','table_position_m':{'x':0.2,'y':0.3,'z':0.0}}],
        'studio_telemetry':{'received_monotonic':5.2,'human_arm':{'state':'tracking'},
                            'g1_simulation':{'state':'simulating','coordinate_frame':{'id':'studio_g1_fixed_base'}}},
    }
    snapshot=_build_spatial_snapshot(state,now=5.5)
    assert snapshot['streams']['iphone']['mode']=='LIVE'
    assert snapshot['streams']['iphone']['source_timestamp']=={'value':42.25,'clock':'ar_session_monotonic_seconds'}
    assert snapshot['streams']['studio']['mode']=='LIVE'
    cube=snapshot['cubes'][0]
    assert cube['positions']['arkit_camera_surface_m']['z']==-0.8
    assert cube['positions']['operator_table_surface_m']['z']==0.03
    assert cube['distances']['camera_to_visible_surface_m']==pytest.approx(0.83)
    assert cube['distances']['camera_to_object_centre_m'] is None
    assert snapshot['frames']['operator_table']['frame']=='operator_table'
    assert snapshot['frames']['robot_base']['state']=='unavailable'
    assert snapshot['g1_simulation']['coordinate_frame']['id']=='studio_g1_fixed_base'
    stale=_build_spatial_snapshot(state,now=8.0)
    assert stale['streams']['iphone']['mode']=='STALE'
    assert stale['streams']['studio']['mode']=='STALE'

def test_studio_spatial_telemetry_endpoint_is_status_only_and_rejects_non_finite_values():
    import copy
    from fastapi.testclient import TestClient
    from h2r.api import app as api
    old=copy.deepcopy(api.latest.get('studio_telemetry'))
    try:
        client=TestClient(api.app)
        payload={'schema_version':1,'sampled_at_utc':'2026-12-28T12:00:00Z','source_timestamp_ms':1234.5,
                 'human_arm':{'state':'partial','coordinate_frame':{'id':'mediapipe_body_relative','units':'m'},'joints':{}},
                 'g1_simulation':{'state':'simulating','coordinate_frame':{'id':'studio_g1_fixed_base','units':'m'},'arms':{}}}
        result=client.post('/api/studio/spatial-telemetry',json=payload)
        assert result.status_code==200 and result.json()['accepted']
        spatial=client.get('/api/status').json()['spatial']
        assert spatial['human_arm']['coordinate_frame']['id']=='mediapipe_body_relative'
        assert spatial['g1_simulation']['coordinate_frame']['id']=='studio_g1_fixed_base'
        bad={**payload,'source_timestamp_ms':float('nan')}
        import json
        assert client.post('/api/studio/spatial-telemetry',content=json.dumps(bad).encode(),headers={'content-type':'application/json'}).status_code==422
    finally:
        if old is None: api.latest.pop('studio_telemetry',None)
        else: api.latest['studio_telemetry']=old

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

def test_cube_region_uses_actual_depth_and_keeps_dimension_claim_conservative():
    import cv2
    from h2r.vision.spatial import TableFrame
    from h2r.vision.pipeline import CubeVision
    frame=np.zeros((120,160,3),dtype=np.uint8);cv2.rectangle(frame,(55,35),(105,85),(0,0,255),-1)
    depth=np.ones((120,160),dtype=np.float32);confidence=np.full((120,160),2,dtype=np.uint8)
    table=TableFrame(np.array([0.,0.,-1.]),np.eye(3),np.array([0.,0.,1.]),.001,.95,.9,500,1.,time.monotonic())
    cube=CubeVision(min_area=200).process(frame,depth_m=depth,depth_confidence=confidence,
        intrinsics=(120.,120.,80.,60.),T_world_camera=np.eye(4),table_frame=table,timestamp=4.25).cubes[0]
    assert cube['timestamp']==4.25
    assert cube['world_surface_m'] is not None and cube['table_position_m'] is not None
    assert cube['table_position_mm']['z']==pytest.approx(0.,abs=1.)
    assert cube['depth_quality']['valid_samples']>100
    assert cube['visibility']['state']=='visible' and cube['visibility']['occlusion']=='unknown'
    assert cube['dimensions']['status']=='partial_surface_estimate'  # visible extents only, unseen depth remains unavailable

def test_experimental_cube_detector_requires_depth_and_two_frame_confirmation():
    import cv2
    frame=np.zeros((240,320,3),dtype=np.uint8)
    cv2.rectangle(frame,(100,80),(150,130),(0,0,255),-1)
    vision=CubeVision(min_area=200,detector_mode='experimental')
    assert vision.process(frame).cubes==[]
    depth=np.ones((240,320),dtype=np.float32)
    depth[80:131,100:151]=0.8
    confidence=np.full(depth.shape,2,dtype=np.uint8)
    kwargs={'depth_m':depth,'depth_confidence':confidence,'intrinsics':(300.,300.,160.,120.),'T_world_camera':np.eye(4)}
    assert vision.process(frame,**kwargs).cubes==[]
    cube=vision.process(frame,**kwargs).cubes[0]
    assert cube['class']=='cube' and cube['detector_mode']=='experimental'
    assert cube['colour']=='red' and cube['depth_quality']['valid_samples']>=12
    assert cube['surface_distance_mm']==pytest.approx(807.4,abs=2)
    assert cube['camera_center_distance_mm'] is None

def test_jpeg_decoder_rejects_truncated_frame():
    from h2r.vision.pipeline import decode_jpeg
    with pytest.raises(ValueError,match='incomplete JPEG'):
        decode_jpeg(b'\xff\xd8truncated')

def test_table_frame_and_bin_preview_routes_are_non_actuating_and_fail_closed():
    import copy
    from fastapi.testclient import TestClient
    from h2r.api import app as api
    from h2r.vision.spatial import calibrate_table_frame
    from h2r.vision.spatial import TableFrame
    h,w=120,160;fx=fy=120.;cx=w/2;cy=h/2
    yy,xx=np.mgrid[:h,:w]
    normal=np.array([0.2,0.,0.979795897]);normal/=np.linalg.norm(normal)
    rays=np.stack(((xx+.5-cx)/fx,-(yy+.5-cy)/fy,-np.ones_like(xx)),axis=-1)
    depth=((-normal[2])/(rays@normal)).astype(np.float32)
    confidence=np.full((h,w),2,dtype=np.uint8)
    meta={'width':w,'height':h,'intrinsics':[fx,fy,cx,cy],'T_world_camera':np.eye(4).tolist(),
          'timestamp':8.0,'tracking':'Normal'}
    old_rgbd=api.latest_rgbd;old_table=api.table_frame;old_bins=copy.deepcopy(api.bin_regions)
    old_latest=copy.deepcopy(api.latest)
    try:
        api.latest_rgbd={'metadata':meta,'depth_m':depth,'depth_confidence':confidence,'received_monotonic':time.monotonic()}
        api.table_frame=None;api.bin_regions={};api.latest['bins']=[]
        client=TestClient(api.app)
        table_result=client.post('/api/vision/table-frame',json={
            'table_polygon':[[12,12],[148,12],[148,108],[12,108]],
            'origin_pixel':[55,70],'x_pixel':[125,70],'y_pixel':[55,25]})
        assert table_result.status_code==200, table_result.text
        assert table_result.json()['calibration']['valid']
        bin_result=client.post('/api/vision/bins',json={'id':'operator-bin-1','colour':'red',
            'image_polygon':[[40,35],[95,35],[95,90],[40,90]]})
        assert bin_result.status_code==200, bin_result.text
        api.latest['phone']={'connected':True,'tracking':'Normal'}
        api.latest['cubes']=[{'id':'cube-1','colour':'red','confidence':.95,
            'table_position_m':{'x':.1,'y':.1,'z':.02}}]
        preview=client.post('/api/sorting/preview',json={'cube_id':'cube-1','destination_bin_id':'operator-bin-1'})
        assert preview.status_code==200
        data=preview.json()
        assert data['state']=='PREVIEW_ONLY' and data['distance_m'] is not None
        assert data['actuation_enabled'] is False and data['ready_for_execution'] is False
        assert any('reachability is unavailable' in reason for reason in data['rejection_reasons'])
        api.latest_rgbd['received_monotonic']=time.monotonic()-3
        stale=client.post('/api/sorting/preview',json={'cube_id':'cube-1','destination_bin_id':'operator-bin-1'}).json()
        assert stale['state']=='INCOMPLETE' and stale['start_table_m'] is None and stale['target_table_m'] is None
        assert any('older than 2 seconds' in reason for reason in stale['rejection_reasons'])
        assert client.post('/api/sorting/confirm').status_code==409
        assert client.delete('/api/vision/table-frame').status_code==200
        assert api.table_frame is None and not api.bin_regions
    finally:
        api.latest_rgbd=old_rgbd;api.table_frame=old_table;api.bin_regions=old_bins
        api.latest.clear();api.latest.update(old_latest)

def test_spatial_calibration_route_rejects_missing_or_stale_sensor_frame():
    from fastapi.testclient import TestClient
    from h2r.api import app as api
    old=api.latest_rgbd
    try:
        api.latest_rgbd=None
        client=TestClient(api.app)
        response=client.post('/api/vision/table-frame',json={'table_polygon':[[0,0],[10,0],[10,10],[0,10]],
            'origin_pixel':[1,1],'x_pixel':[8,1],'y_pixel':[1,8]})
        assert response.status_code==409 and 'no decoded' in response.json()['detail']
    finally:
        api.latest_rgbd=old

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

def test_depth_mjpeg_stream_emits_actual_preview_only_for_new_sensor_frames():
    import asyncio
    from h2r.api import app as api

    async def exercise():
        old_jpeg,old_depth,old_id,old_depth_id=api.latest_phone_jpeg,api.latest_phone_depth_jpeg,api.latest_phone_frame_id,api.latest_phone_depth_frame_id
        api.latest_phone_depth_jpeg=b'actual-depth-preview';api.latest_phone_depth_frame_id=old_depth_id+1
        response=await api.phone_depth_stream();iterator=response.body_iterator
        try:
            first=await asyncio.wait_for(anext(iterator),timeout=1)
            assert b'actual-depth-preview' in first and b'image/jpeg' in first
            waiting=asyncio.create_task(anext(iterator));await asyncio.sleep(.1)
            assert not waiting.done()
            api.latest_phone_depth_jpeg=b'next-actual-depth';api.latest_phone_depth_frame_id+=1
            second=await asyncio.wait_for(waiting,timeout=1)
            assert b'next-actual-depth' in second
        finally:
            await iterator.aclose()
            api.latest_phone_jpeg,api.latest_phone_depth_jpeg,api.latest_phone_frame_id,api.latest_phone_depth_frame_id=old_jpeg,old_depth,old_id,old_depth_id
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
