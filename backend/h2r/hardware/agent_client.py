"""Raspberry Pi status client. This version has no servo command path by design."""
import argparse
import asyncio
import json
import time

async def run(url: str, interval_s: float=1.0):
    try:
        from websockets.asyncio.client import connect
    except ImportError as exc:
        raise RuntimeError("install the websockets dependency to run the Pi status client") from exc
    async with connect(url,max_size=1024*1024,ping_interval=20,ping_timeout=20) as socket:
        ready=json.loads(await socket.recv())
        if ready.get('type')!='ready' or ready.get('protocol')!='H2R-AGENT/1' or ready.get('hardware_commands') is not False:
            raise RuntimeError('backend agent protocol or actuator gate mismatch')
        await socket.send(json.dumps({'type':'hello','protocol':'H2R-AGENT/1','agent':'raspberry-pi','mode':'simulated'}))
        while True:
            await socket.send(json.dumps({'type':'status','protocol':'H2R-AGENT/1','mode':'simulated','hardware_detected':False,'calibration_complete':False,'motors_enabled':False,'timestamp':time.time()}))
            await asyncio.sleep(interval_s)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True,help='Laptop address, e.g. ws://192.168.1.20:8000/ws/agent')
    parser.add_argument('--interval',type=float,default=1.0)
    args=parser.parse_args()
    if args.interval<.2: parser.error('--interval must be at least 0.2 seconds')
    asyncio.run(run(args.url,args.interval))

if __name__=='__main__': main()
