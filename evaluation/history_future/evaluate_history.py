"""Original fixed cases excluding S0, with episode-local image history."""
import argparse,fcntl,json,signal,sys,time
from multiprocessing.connection import Client
from pathlib import Path
import torch
import numpy as np
from checkpoint import load_bc
from runtime import build
from history_rollout import HistoryRollout

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--socket',required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--fixed-cases',type=Path,required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
lock=open(Path(args.socket).with_suffix('.evaluation.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
policy,processor=build(args.root)
ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
load_bc(policy,ck['policy'])
assert ck.get('step',15000+ck.get('update',0))==args.step
del ck
policy.requires_grad_(False).eval();torch.cuda.empty_cache()
runtime=HistoryRollout(policy,processor)
timings=dict(action_calls=0,action_seconds=0.,max_action_seconds=0.,reset_seconds=0.,step_seconds=0.,checkpoint=str(args.checkpoint),flow_steps=4,future_queries=196)
def timed_action(obs,collect=False):
    active=runtime.active.copy()
    begun=time.monotonic();result=runtime.action(obs,collect)
    assert result[0].shape==(len(active),8,6) and np.isfinite(result[0]).all()
    assert (abs(result[0][:,:,:5])<=100).all() and ((result[0][:,:,5]>=0)&(result[0][:,:,5]<=100)).all()
    elapsed=time.monotonic()-begun
    timings['action_calls']+=1;timings['action_seconds']+=elapsed
    timings['max_action_seconds']=max(timings['max_action_seconds'],elapsed)
    if args.smoke:
        snapshot=dict(ticks=runtime.ticks.tolist(),active=active.tolist(),history_ticks=[[t for t,_ in queue] for queue in runtime.frames])
        timings.setdefault('first_action_history',snapshot);timings['last_action_history']=snapshot
    return result

def save_frames(obs,prefix):
    for camera in ('side','wrist'):
        frame=obs[1][camera][0];assert isinstance(frame,bytes)
        (args.output/f'{prefix}_{camera}.jpg').write_bytes(frame)
reference=Path(__file__).parent/'reference'/'validation50.py'
source=reference.read_text();old='Path("/work/code/episodes.json")';assert source.count(old)==1
source=source.replace(old,'Path('+repr(str(args.manifest))+')')
assert source.count('validation50-epoch-')==1 and source.count('total=50')==1
source=source.replace('validation50-epoch-','validation45-epoch-').replace('total=50','total=len(cases)')
namespace={'__name__':'history_fixed50','__file__':str(reference)};exec(compile(source,str(reference),'exec'),namespace)
fixed=[case for case in namespace['schedule'](json.loads(args.manifest.read_text())) if case['task']!='S0']
assert len(fixed)==45
assert fixed==json.loads(args.fixed_cases.read_text()),'Original case/seed/layout identity changed'
namespace['schedule']=lambda index:fixed
if args.smoke:
    namespace['schedule']=lambda index:fixed[:4]
    args.output=args.output/'smoke';args.output.mkdir(exist_ok=True)
def timeout(signum,frame):raise TimeoutError('Simulator RPC deadline')
signal.signal(signal.SIGALRM,timeout);signal.alarm(240)
try:conn=Client(args.socket,family='AF_UNIX')
finally:signal.alarm(0)
def rpc(method,arg):
    begun=time.monotonic()
    signal.alarm(240)
    try:
        conn.send((method,arg))
        if not conn.poll(240):raise TimeoutError(method)
        result=conn.recv()
    finally:signal.alarm(0)
    if method in ('reset','step'):timings[method+'_seconds']+=time.monotonic()-begun
    if method=='reset':
        obs,labels=result
        cases=arg[1];assert isinstance(cases,list)
        runtime.reset(len(labels),[case['seed'] for case in cases])
        if args.smoke:
            timings['reset_history']=dict(ticks=runtime.ticks.tolist(),queue_lengths=[len(x) for x in runtime.frames],initial_empty=all(x is None for x in runtime.initial))
            assert not runtime.ticks.any() and timings['reset_history']['initial_empty'] and not any(timings['reset_history']['queue_lengths'])
            save_frames(obs,'initial')
    elif method=='step':
        obs,reward,done,won,elapsed=result
        runtime.advance(elapsed,done)
        if args.smoke and all(done):save_frames(obs,'final')
    return result
score=namespace['evaluate'](timed_action,rpc,args.output,args.step)
timings['mean_action_seconds']=timings['action_seconds']/max(1,timings['action_calls'])
timings['smoke_only']=args.smoke
(args.output/f'runtime_timing-{args.step}.json').write_text(json.dumps(timings,indent=2))
print('HISTORY_VALIDATION_COMPLETE',args.step,score,flush=True)
