"""Local-only command endpoint; sensors/recorder/inference run off control loop."""
import argparse,importlib,json,os,secrets,signal,threading,time,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from controller import Controller
from recording import Recorder
from dataset import check,statistics,export


def run(config_path,output,seconds=None,script=None):
    config=json.loads(Path(config_path).read_text(encoding='utf-8-sig'))
    module,name=config.get('factory','mock_adapter:factory').split(':')
    devices=getattr(importlib.import_module(module),name)(config)
    robot,camera,policy=(devices[k] for k in ('robot','camera','policy'))
    rec=Recorder(output,dict(config=config,mode=config['controller'].get('motion_mode','mock')),int(config.get('min_free_gib',2)*1024**3))
    control=Controller(robot,policy,rec,config['controller']);shutdown=threading.Event();latest={};lock=threading.Lock()
    token=secrets.token_hex(24);(Path(output)/'control.token').write_text(token);os.chmod(Path(output)/'control.token',0o600)
    
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            if self.headers.get('Authorization')!='Bearer '+token or self.headers.get('Origin'):
                self.send_error(403);return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<1 or length>16384:raise ValueError('Invalid payload size')
                message=json.loads(self.rfile.read(length));name=message.pop('command')
                if name=='quit':control.command('stop');shutdown.set()
                else:control.command(name,**message)
                self.send_response(200);self.end_headers();self.wfile.write(b'{"accepted":true}')
            except Exception as e:self.send_error(400,str(e))
    try:server=ThreadingHTTPServer(('127.0.0.1',config.get('control_port',8765)),Handler)
    except BaseException:
        control.close();camera.close();robot.close();rec.close();raise
    (Path(output)/'control.json').write_text(json.dumps({'port':server.server_port}))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    start=time.monotonic();origin=time.monotonic_ns()
    def capture():
        previous=-1
        try:
            while not shutdown.is_set():
                frame=camera.read();now=min(frame['camera_timestamps_ns'].values());index=max(previous+1,round((now-origin)*30/1e9))
                frame.update(index=index,time_ns=now,dropped=max(0,index-previous-1),episode_id=control.episode,control_state=control.state,source={'policy':'policy','human':'human','scripted':'scripted'}.get(control.state,'transition'))
                previous=index;rec.frame(frame);control.add_frame(frame)
                with lock:latest['frame']=frame
                shutdown.wait(max(0,(index+1)/30-(time.monotonic_ns()-origin)/1e9))
        except BaseException as e:
            with lock:latest['error']='camera_or_recording:'+str(e)
            control.command('stop')
    def state_reader():
        try:
            while not shutdown.is_set():
                read_start=time.monotonic_ns();follower=robot.read_state();follower_end=time.monotonic_ns()
                leader_start=time.monotonic_ns();leader=robot.read_leader();leader_end=time.monotonic_ns()
                with lock:latest['obs']=dict(follower=follower,leader=leader,time_ns=read_start,read_finished_ns=leader_end,measurement_intervals_ns={'follower':[read_start,follower_end],'leader':[leader_start,leader_end]})
                shutdown.wait(1/30)
        except BaseException as e:
            with lock:latest['error']='joint_read:'+str(e)
            control.command('stop')
    capture_thread=threading.Thread(target=capture,daemon=True,name='capture');capture_thread.start()
    state_thread=threading.Thread(target=state_reader,daemon=True,name='joint-reader');state_thread.start()
    def interrupt(*_):control.command('stop');shutdown.set()
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    schedule=[] if script is None else json.loads(Path(script).read_text(encoding='utf-8-sig'))
    try:
        while not shutdown.is_set() and (seconds is None or time.monotonic()-start<seconds):
            tick_start=time.monotonic()
            with lock:obs=latest.get('obs');frame=latest.get('frame');error=latest.get('error')
            if error or rec.error:control.command('stop')
            while schedule and time.monotonic()-start>=schedule[0]['at_s']:
                msg=dict(schedule.pop(0));msg.pop('at_s');control.command(msg.pop('command'),**msg)
            if obs is not None and frame is not None:
                control.tick(obs,frame)
            if error or rec.error:raise RuntimeError(error or rec.error)
            shutdown.wait(max(0,1/30-(time.monotonic()-tick_start)))
    finally:
        control.command('stop')
        with lock:obs=latest.get('obs');frame=latest.get('frame')
        if obs is not None and frame is not None:
            try:control.tick(obs,frame)
            except Exception:pass
        shutdown.set();control.close();server.shutdown();server.server_close()
        # Drivers must have bounded I/O; no torque change is requested here.
        capture_thread.join(timeout=2);state_thread.join(timeout=2)
        if not capture_thread.is_alive():camera.close()
        if not state_thread.is_alive():robot.close()
        if capture_thread.is_alive() or state_thread.is_alive():
            rec.event(dict(event='shutdown_io_timeout',time_ns=time.monotonic_ns(),episode_id=control.episode,detail='A sensor read did not return; process exit releases descriptors; inspect hardware before restart'))
        rec.close()
    return check(output)


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('run');p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--seconds',type=float);p.add_argument('--script')
    p=sub.add_parser('command');p.add_argument('--session',required=True);p.add_argument('command');p.add_argument('--args',default='{}')
    for name in ('check','stats','capacity'):
        p=sub.add_parser(name);p.add_argument('session')
    p=sub.add_parser('export');p.add_argument('session');p.add_argument('--output',required=True)
    a=parser.parse_args()
    if a.mode=='run':result=run(a.config,a.output,a.seconds,a.script)
    elif a.mode=='command':
        root=Path(a.session);port=json.loads((root/'control.json').read_text())['port'];token=(root/'control.token').read_text()
        data=json.dumps(dict(command=a.command,**json.loads(a.args))).encode()
        req=urllib.request.Request(f'http://127.0.0.1:{port}/',data=data,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=2) as response:result=json.load(response)
    elif a.mode in ('check','capacity'):result=check(a.session)
    elif a.mode=='stats':result=statistics(a.session)
    else:result=export(a.session,a.output)
    print(json.dumps(result,indent=2))
    if a.mode=='check' and not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
