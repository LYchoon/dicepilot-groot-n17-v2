"""Small deterministic controller; only tick() may write motor targets."""
from collections import deque
from concurrent.futures import Future
from hardware_adapter import TransientBusBusy
import math, queue, time, uuid, threading

TASKS=('L1','L2','CW','CCW','S1','S2','S4')

class Controller:
    def __init__(self, robot, policy, recorder, config):
        self.robot,self.policy,self.recorder,self.config=robot,policy,recorder,config
        if config.get('motion_mode','mock')!='mock' and (not isinstance(config.get('motor_busy_max_ms'),(float,int)) or not 0<config['motor_busy_max_ms']<=1000):raise ValueError('Set a measured, bounded motor_busy_max_ms for real hardware')
        for key in ('alignment_tolerance','waypoint_tolerance','max_speed','retreat_speed'):
            values=config[key]
            if len(values)!=6 or not all(math.isfinite(x) and x>0 for x in values):raise ValueError('Invalid '+key)
        if len(config['joint_limits'])!=6 or any(len(v)!=2 or not all(math.isfinite(x) for x in v) or v[0]>=v[1] for v in config['joint_limits']):raise ValueError('Invalid joint limits')
        for waypoint in config.get('retreat_waypoints',[]):
            if len(waypoint)!=6 or not all(math.isfinite(x) and lo<=x<=hi for x,(lo,hi) in zip(waypoint,config['joint_limits'])):raise ValueError('Invalid retreat waypoint')
        self.state='idle'; self.episode=None; self.generation=0; self.request=0
        self.commands=queue.Queue(); self.stop_requested=False; self.pending=None
        self.authority=threading.RLock(); self.revoked=False; self.frame_lock=threading.Lock()
        self.actions=deque(); self.last_target=None; self.last_ns=None; self.outcome=None
        self.motor_busy_since=None; self.loading=None; self.frame_start=None; self.initial=None; self.frames={}; self.taken=False
        self.script=deque(); self.last_inference_ns=0; self.inference_latencies=[]

    def command(self, name, **args):
        with self.authority:
            if name=='stop': self.stop_requested=True
            if name in ('stop','takeover','cancel','done'):self.revoked=True
            self.commands.put((name,args))

    def event(self,name,now,**values):
        self.recorder.event(dict(event=name,time_ns=now,episode_id=self.episode,state=self.state,**values))

    def invalidate(self):
        self.generation+=1; self.actions.clear()

    def fault(self,reason,now):
        self.invalidate(); self.state='fault'; self.event('fault',now,reason=reason)

    def add_frame(self,frame):
        with self.frame_lock:self._add_frame(frame)

    def _add_frame(self,frame):
        if self.episode is None:return
        if self.initial is None:
            self.initial=frame; self.frame_start=frame['index']
        self.frames[frame['index']]=frame
        # Initial is retained separately; queue covers actual camera history.
        for key in list(self.frames):
            if key<frame['index']-64:del self.frames[key]

    def history(self,frame):
        with self.frame_lock:return self._history(frame)

    def _history(self,frame):
        t=frame['index']-self.frame_start
        indices=[self.frame_start,max(self.frame_start,frame['index']-16),max(self.frame_start,frame['index']-8),frame['index']]
        result=[self.initial if i==self.frame_start else self.frames.get(i) for i in indices]
        if any(x is None for x in result):raise ValueError('Missing exact history frame (camera drop)')
        return result,[True,t>=16,t>=8,True],t

    def _finish(self,now,reason):
        self.event('episode_end',now,outcome=self.outcome or reason,returned_to_standby=reason=='returned',end_frame_index=self.current_frame['index'])
        with self.frame_lock:
            self.episode=None; self.state='idle'; self.actions.clear(); self.initial=None; self.frame_start=None; self.frames.clear()

    def _retreat(self,obs,now,args):
        # No inferred collision clearance or simulation home. Operator approves
        # this specific path from current measured pose and releases any object.
        path=self.config.get('retreat_waypoints',[])
        if not args.get('path_clear') or not args.get('object_released') or not path:
            self.state='hold'; self.event('retreat_waiting',now);return
        self.script=deque([list(x) for x in path]); self.last_target=list(obs['follower'])
        self.revoked=False;self.state='scripted';self.event('retreat_started',now,measured_start=obs['follower'])

    def _command(self,name,args,obs,now):
        if name=='stop':return
        if name=='recover':
            if self.state not in ('fault','hold'):raise ValueError('recover only in hold/fault')
            if not args.get('operator_confirmed'):raise ValueError('Explicit onsite recovery confirmation required')
            self.stop_requested=False;self.motor_busy_since=None
            if self.episode:self._finish(now,'operator_recovered')
            else:self.state='idle'
        elif name in ('start','commission'):
            if self.state!='idle':raise ValueError('start only idle')
            if self.loading is not None or (self.pending is not None and not self.pending.done()):raise ValueError('Inference/loading is still running; remain stopped and restart local service if hung')
            mode=self.config.get('motion_mode','mock')
            if name=='start' and mode not in ('mock','policy'):raise ValueError('Policy motion is not authorized')
            if name=='commission' and mode not in ('mock','commissioning'):raise ValueError('Not commissioning mode')
            if args.get('task') not in TASKS:raise ValueError('Unknown task or excluded S0')
            self.invalidate();self.motor_busy_since=None;self.commissioning=name=='commission'
            with self.frame_lock:
                self.episode=str(uuid.uuid4());self.initial=self.current_frame;self.frame_start=self.current_frame['index'];self.frames={self.frame_start:self.current_frame}
            self.taken=self.commissioning;self.outcome=None
            self.prompt=args['prompt'];self.task=args['task'];self.last_target=list(obs['follower'])
            self.revoked=False;self.state='transition' if self.commissioning else 'policy';self.event('episode_start',now,task=self.task,prompt=self.prompt,checkpoint=self.config['checkpoint'],config=self.config,commissioning=self.commissioning,initial_frame_index=self.current_frame['index'])
        elif name=='takeover':
            if self.state!='policy':raise ValueError('takeover only during policy')
            self.invalidate();self.taken=True;self.state='transition';self.last_target=list(obs['follower'])
            self.event('takeover',now,reason=args.get('reason','unspecified'),follower=obs['follower'],leader=obs['leader'])
        elif name=='align':
            if self.state!='transition':raise ValueError('align only during transition')
            tolerance=self.config['alignment_tolerance']
            if any(abs(a-b)>e for a,b,e in zip(obs['leader'],obs['follower'],tolerance)):
                self.event('alignment_rejected',now);return
            self.revoked=False;self.state='human';self.event('human_started',now)
        elif name=='done':
            if self.state not in ('policy','human'):raise ValueError('done only policy/human')
            self.outcome='invalid' if self.commissioning else ('human_success' if self.taken else 'autonomous_success')
            self.event('task_complete',now,judgement='human',completion_source=self.state,outcome=self.outcome)
            self.invalidate();self._retreat(obs,now,args)
        elif name=='cancel':
            if self.episode is None:return
            self.outcome=args.get('outcome','cancelled')
            if self.outcome not in ('cancelled','failed','timeout','invalid'):raise ValueError('Invalid outcome')
            self.event('task_cancelled',now,outcome=self.outcome);self.invalidate();self._retreat(obs,now,args)
        elif name=='retreat':
            if self.state!='hold':raise ValueError('retreat only hold')
            self._retreat(obs,now,args)
        elif name=='checkpoint':
            if self.config.get('motion_mode','mock')!='mock':raise ValueError('Real checkpoint switch: idle, quit, validate new checkpoint/config, restart a new session')
            if self.state!='idle' or (self.pending is not None and not self.pending.done()):raise ValueError('Checkpoint switch requires idle and no running inference')
            self.invalidate(); self.state='loading'; checkpoint=args['checkpoint']; self.loading=Future()
            future=self.loading
            def switch():
                try:self.policy.switch_checkpoint(checkpoint);future.set_result(checkpoint)
                except BaseException as e:future.set_exception(e)
            threading.Thread(target=switch,daemon=True,name='checkpoint-loader').start()
            self.event('checkpoint_loading',now,checkpoint=checkpoint)
        else:raise ValueError('Unknown command')

    def tick(self,obs,frame,now=None):
        now=time.monotonic_ns() if now is None else now
        self.current_frame=frame
        dt=1/30 if self.last_ns is None else min((now-self.last_ns)/1e9,1/30)
        self.last_ns=now
        batch=[]
        while not self.commands.empty():batch.append(self.commands.get_nowait())
        stop_in_batch=any(name=='stop' for name,_ in batch)
        if self.stop_requested and self.state!='fault':self.fault('operator_stop',now)
        for name,args in batch:
            if stop_in_batch:continue
            if self.stop_requested and name not in ('stop','recover'):continue
            try:self._command(name,args,obs,now)
            except (ValueError,KeyError) as e:self.event('command_rejected',now,command=name,reason=str(e))
        if self.loading is not None and self.loading.done():
            try:
                checkpoint=self.loading.result();self.config['checkpoint']=checkpoint
                if self.state=='loading':self.state='idle'
                self.event('checkpoint_changed',now,checkpoint=checkpoint)
            except Exception as e:self.fault('checkpoint_load:'+str(e),now)
            self.loading=None
        valid_state=all(len(obs.get(key,[]))==6 and all(math.isfinite(x) for x in obs[key]) for key in ('follower','leader'))
        if valid_state and any(not lo<=q<=hi for q,(lo,hi) in zip(obs['follower'],self.config['joint_limits'])):valid_state=False
        if not valid_state or now-obs.get('time_ns',0)>self.config.get('state_max_age_ms',100)*1000000:
            self.fault('invalid_or_stale_state',now);return
        self.add_frame(frame)
        if now-min(frame.get('camera_timestamps_ns',{'frame':frame['time_ns']}).values())>self.config['camera_max_age_ms']*1000000:
            self.fault('camera_stale',now)
        if not all(math.isfinite(x) for x in obs['follower']+obs['leader']):self.fault('nonfinite_state',now)
        if self.pending is not None and self.pending.done():
            try:
                response=self.pending.result()
                identity=(response['episode_id'],response['request_id'],response['checkpoint_id'])
                if self.state=='policy' and identity==self.pending_identity and self.pending_generation==self.generation:
                    if now-self.last_inference_ns<=self.config['response_max_age_ms']*1000000:
                        values=response['actions']; n=min(self.config['execute_steps'],len(values))
                        if n<1 or any(len(a)!=6 or not all(math.isfinite(x) for x in a) for a in values):raise ValueError('Invalid policy actions')
                        self.actions.extend(values[:n]);self.event('policy_response',now,request_id=response['request_id'],predicted_actions=values,latency_ms=(now-self.last_inference_ns)/1e6)
                    else:self.event('response_rejected',now,reason='stale',request_id=response.get('request_id'),response_episode_id=response.get('episode_id'))
                else:self.event('response_rejected',now,reason='identity_or_authority',request_id=response.get('request_id'),response_episode_id=response.get('episode_id'))
            except Exception as e:
                if self.state=='policy':self.fault('inference_error:'+str(e),now)
            self.pending=None
        desired=None;source={'policy':'policy','human':'human','scripted':'scripted'}.get(self.state,'transition')
        if self.state=='policy':
            if self.actions:desired=self.actions.popleft()
            if self.pending is None and not self.actions:
                try:
                    history,valid,t=self.history(frame);self.request+=1
                    request=dict(episode_id=self.episode,request_id=self.request,checkpoint_id=self.config['checkpoint']['sha256'],state=obs['follower'],prompt=self.prompt,history=[dict(f,frame_index=f['index']-self.frame_start) for f in history],history_valid=valid,frame_index=t)
                    self.pending_identity=(self.episode,self.request,self.config['checkpoint']['sha256']);self.pending_generation=self.generation
                    self.event('policy_request',now,request_id=self.request,checkpoint_id=request['checkpoint_id'],frame_index=t,history_frame_ids=[f['index'] for f in history],history_timestamps_ns=[f['time_ns'] for f in history],history_valid=valid,measurement_time_ns=obs['time_ns'],measured_state=obs['follower'])
                    self.last_inference_ns=now;self.pending=Future()
                    future=self.pending
                    def infer():
                        try:future.set_result(self.policy.infer(request))
                        except BaseException as error:future.set_exception(error)
                    threading.Thread(target=infer,daemon=True,name='policy').start()
                except ValueError as e:self.fault(str(e),now)
        elif self.state=='human':desired=obs['leader']
        elif self.state=='scripted':
            if not self.script:self._finish(now,'returned')
            else:
                desired=self.script[0]
                if all(abs(a-b)<=e for a,b,e in zip(obs['follower'],desired,self.config['waypoint_tolerance'])):self.script.popleft()
        dispatched=None;dispatch_started_ns=None;dispatch_finished_ns=None
        if desired is not None and not self.stop_requested:
            limits=self.config['joint_limits'];speed=self.config['retreat_speed'] if source=='scripted' else self.config['max_speed']
            measured=obs['follower']
            target=[min(hi,max(lo,q+max(-v*dt,min(v*dt,d-q)))) for d,q,v,(lo,hi) in zip(desired,measured,speed,limits)]
            # Single writer. Driver must use bounded I/O and return sent target.
            try:
                with self.authority:
                    if not self.stop_requested and not self.revoked:
                        dispatch_started_ns=time.monotonic_ns();actual=self.robot.write_target(target);dispatch_finished_ns=time.monotonic_ns();dispatched=target if actual is None else actual;self.last_target=dispatched;self.motor_busy_since=None
            except TransientBusBusy:
                if self.motor_busy_since is None:self.motor_busy_since=now
                self.event('motor_target_skipped',now,reason='bus_busy',source=source,desired=desired)
                if now-self.motor_busy_since>=self.config.get('motor_busy_max_ms',100)*1000000:self.fault('motor_bus_busy_timeout',now)
            except Exception as e:self.fault('motor_write:'+str(e),now)
        self.recorder.sample(dict(time_ns=now,episode_id=self.episode,frame_id=frame['index'],source=source,state=self.state,follower=obs['follower'],leader=obs['leader'],desired=desired,dispatched=dispatched,dispatch_started_ns=dispatch_started_ns,dispatch_finished_ns=dispatch_finished_ns,measurement_time_ns=obs['time_ns'],measurement_intervals_ns=obs.get('measurement_intervals_ns',{})))

    def close(self):
        self.stop_requested=True;self.invalidate()
