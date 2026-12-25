"""Versioned H2R phone packet: H2R1 + uint32 BE metadata length + JSON + RGB JPEG + optional depth payload."""
import json, struct
MAGIC=b'H2R1'; MAX_META=64*1024; MAX_FRAME=8*1024*1024; MAX_DEPTH=16*1024*1024

def encode_packet(metadata: dict, jpeg: bytes, depth: bytes=b'') -> bytes:
    meta=dict(metadata);meta['rgb_length']=len(jpeg);meta['depth_length']=len(depth)
    raw=json.dumps(meta,separators=(',',':')).encode('utf-8')
    if len(raw)>MAX_META or len(jpeg)>MAX_FRAME or len(depth)>MAX_DEPTH: raise ValueError('phone packet too large')
    return MAGIC+struct.pack('!I',len(raw))+raw+jpeg+depth

def decode_packet(packet: bytes):
    if len(packet)<8 or packet[:4]!=MAGIC: raise ValueError('invalid H2R phone packet header')
    n=struct.unpack('!I',packet[4:8])[0]
    if n>MAX_META or len(packet)<8+n: raise ValueError('invalid H2R phone packet length')
    try: metadata=json.loads(packet[8:8+n].decode('utf-8'))
    except (UnicodeDecodeError,json.JSONDecodeError) as exc: raise ValueError('invalid phone metadata JSON') from exc
    if not isinstance(metadata,dict): raise ValueError('phone metadata must be an object')
    try: rgb_len=int(metadata.get('rgb_length',len(packet)-8-n));depth_len=int(metadata.get('depth_length',0))
    except (TypeError,ValueError,OverflowError) as exc: raise ValueError('invalid phone payload lengths') from exc
    body=packet[8+n:]
    if rgb_len<1 or rgb_len>MAX_FRAME or depth_len<0 or depth_len>MAX_DEPTH or len(body)!=rgb_len+depth_len: raise ValueError('invalid phone payload lengths')
    return metadata,body[:rgb_len],body[rgb_len:]

def validate_depth_payload(metadata: dict, depth: bytes) -> None:
    if metadata.get('version',1)!=1: raise ValueError('unsupported H2R phone packet version')
    available=metadata.get('depth_available',False)
    if not isinstance(available,bool): raise ValueError('depth_available must be boolean')
    if not available:
        if depth or int(metadata.get('depth_values_length',0)) or int(metadata.get('confidence_length',0)):
            raise ValueError('depth marked unavailable but depth bytes were supplied')
        return
    width,height=metadata.get('depth_width'),metadata.get('depth_height')
    if not isinstance(width,int) or not isinstance(height,int) or width<=0 or height<=0 or width*height>3_000_000:
        raise ValueError('invalid depth dimensions')
    if metadata.get('depth_format')!='float32_meters_little_endian': raise ValueError('unsupported depth format')
    value_length=metadata.get('depth_values_length');confidence_length=metadata.get('confidence_length',0)
    confidence_width=metadata.get('confidence_width',0);confidence_height=metadata.get('confidence_height',0)
    if not isinstance(value_length,int) or isinstance(value_length,bool) or value_length!=width*height*4:
        raise ValueError('Float32 depth payload length does not match dimensions')
    if not isinstance(confidence_length,int) or isinstance(confidence_length,bool) or confidence_length not in (0,width*height):
        raise ValueError('confidence payload length does not match dimensions')
    if confidence_length and (confidence_width!=width or confidence_height!=height or metadata.get('confidence_format')!='uint8'):
        raise ValueError('confidence dimensions or format do not match depth')
    if not confidence_length and (confidence_width not in (0,None) or confidence_height not in (0,None)):
        raise ValueError('confidence dimensions supplied without confidence bytes')
    if len(depth)!=value_length+confidence_length: raise ValueError('depth payload section lengths do not match')

def decode_depth_payload(metadata: dict, depth: bytes):
    """Return (float32 metres, optional uint8 confidence) arrays after contract validation."""
    validate_depth_payload(metadata,depth)
    if not depth: return None,None
    import numpy as np
    width,height=metadata['depth_width'],metadata['depth_height']
    n=metadata['depth_values_length']
    values=np.frombuffer(depth[:n],dtype='<f4').reshape(height,width).astype(np.float32,copy=False)
    if not np.isfinite(values).all(): raise ValueError('depth contains non-finite values')
    confidence=None
    if metadata.get('confidence_length'):
        confidence=np.frombuffer(depth[n:],dtype=np.uint8).reshape(height,width)
    return values,confidence
