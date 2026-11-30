"""Independent fault injection: no motors, server or model is connected."""
import threading
import time
import unittest
import tempfile
import json
from pathlib import Path
from controller import Controller


class Robot:
    def __init__(self): self.sent=[]
    def write_target(self, target): self.sent.append(target); return target


class Recorder:
    def __init__(self): self.events=[];self.samples=[]
    def event(self, event): self.events.append(event)
    def sample(self, sample): self.samples.append(sample)


class Policy:
    def __init__(self): self.release=threading.Event();self.started=threading.Event()
    def infer(self, request):
        self.started.set();self.release.wait(5)
        return {k:request[k] for k in ('episode_id','request_id','checkpoint_id')} | {'actions':[[20.]*6]*8}
    def switch_checkpoint(self, checkpoint): pass


def fixture():
    robot,policy,recorder=Robot(),Policy(),Recorder()
    cfg={'checkpoint':{'sha256':'test'},'alignment_tolerance':[1.]*6,
         'retreat_waypoints':[[0.]*6],'camera_max_age_ms':100,'state_max_age_ms':100,
         'response_max_age_ms':2000,'execute_steps':8,'waypoint_tolerance':[.1]*6,
         'joint_limits':[[-100,100]]*6,'retreat_speed':[1.]*6,'max_speed':[10.]*6}
    c=Controller(robot,policy,recorder,cfg)
    return c,robot,policy,recorder


def tick(c, index=0, leader=None, follower=None):
    now=time.monotonic_ns()
    obs={'time_ns':now,'follower':[0.]*6 if follower is None else follower,
         'leader':[0.]*6 if leader is None else leader}
    frame={'index':index,'time_ns':now,'side':None,'wrist':None}
    c.tick(obs,frame,now)


class FaultTests(unittest.TestCase):
    def test_hung_inference_stop_and_close(self):
        c,r,p,_=fixture();c.command('start',task='L1',prompt='move');tick(c)
        self.assertTrue(p.started.wait(.5))
        began=time.monotonic();c.command('stop');tick(c,1);c.close()
        self.assertLess(time.monotonic()-began,.1)
        self.assertEqual(c.state,'fault');self.assertEqual(r.sent,[])
        p.release.set()

    def test_hung_request_cannot_silently_start_new_policy_episode(self):
        c,r,p,rec=fixture();c.command('start',task='L1',prompt='move');tick(c)
        self.assertTrue(p.started.wait(.5));c.command('stop');tick(c,1)
        c.command('recover',operator_confirmed=True);tick(c,2)
        c.command('start',task='L1',prompt='again');tick(c,3)
        self.assertNotEqual(c.state,'policy')
        self.assertTrue(any(e['event']=='command_rejected' for e in rec.events))
        self.assertFalse(r.sent);p.release.set();c.close()

    def test_late_reply_after_takeover_never_moves_follower(self):
        c,r,p,rec=fixture();c.command('start',task='L1',prompt='move');tick(c)
        self.assertTrue(p.started.wait(.5));c.command('takeover',reason='miss');tick(c,1)
        p.release.set()
        deadline=time.monotonic()+1
        while not c.pending.done() and time.monotonic()<deadline:time.sleep(.001)
        tick(c,2);self.assertEqual(c.state,'transition');self.assertEqual(r.sent,[])
        self.assertTrue(any(e['event']=='response_rejected' for e in rec.events))
        c.command('align');tick(c,3,leader=[10.]*6)
        self.assertEqual(c.state,'transition');self.assertEqual(r.sent,[])
        c.command('align');tick(c,4)
        self.assertEqual(c.state,'human');c.close()

    def test_same_cycle_stop_dominates_recover(self):
        for order in [('recover','stop'),('stop','recover')]:
            c,r,p,_=fixture();c.state='fault'
            for name in order:c.command(name,operator_confirmed=True)
            tick(c)
            self.assertEqual(c.state,'fault',order)
            self.assertTrue(c.stop_requested,order);self.assertEqual(r.sent,[]);c.close()

    def test_short_observation_fails_closed(self):
        c,r,p,_=fixture();c.state='human';tick(c,follower=[0.]*5,leader=[0.]*5)
        self.assertEqual(c.state,'fault');self.assertEqual(r.sent,[]);c.close()

    def test_history_is_frame_indexed_not_inference_indexed(self):
        c,r,p,_=fixture();c.command('start',task='L1',prompt='move');tick(c,100)
        self.assertTrue(p.started.wait(.5))
        for i in range(101,125):c.add_frame({'index':i,'time_ns':time.monotonic_ns()})
        history,valid,t=c.history({'index':124})
        self.assertEqual([x['index'] for x in history],[100,108,116,124])
        self.assertEqual(valid,[True]*4);self.assertEqual(t,24)
        p.release.set();c.close()

    def test_controller_request_matches_real_policy_protocol(self):
        from policy_adapter import validate_request
        class ProtocolPolicy(Policy):
            def infer(self, request):
                validate_request(request,'test')
                return {k:request[k] for k in ('episode_id','request_id','checkpoint_id')} | {'actions':[[0.]*6]*16}
        c,r,p,rec=fixture();c.policy=ProtocolPolicy()
        c.command('start',task='L1',prompt='move');tick(c,987)
        deadline=time.monotonic()+1
        while not c.pending.done() and time.monotonic()<deadline:time.sleep(.001)
        self.assertIsNone(c.pending.exception())
        tick(c,988)
        self.assertEqual(c.state,'policy');self.assertTrue(r.sent);c.close()

    def test_episode_initial_frame_is_atomic_against_capture(self):
        c,r,p,rec=fixture();record=rec.event
        def event(row):
            record(row)
            if row['event']=='episode_start':
                c.add_frame({'index':101,'time_ns':time.monotonic_ns()})
        rec.event=event
        c.command('start',task='L1',prompt='move');tick(c,100)
        self.assertEqual(c.frame_start,100)
        self.assertEqual(c.initial['index'],100)
        self.assertEqual(c.history({'index':100})[2],0)
        p.release.set();c.close()

    def test_physical_checkpoint_switch_cannot_reuse_gate(self):
        c,r,p,rec=fixture();c.config['motion_mode']='policy'
        c.command('checkpoint',checkpoint={'sha256':'different'});tick(c)
        self.assertEqual(c.config['checkpoint']['sha256'],'test')
        self.assertEqual(c.state,'idle')
        self.assertTrue(any(e['event']=='command_rejected' for e in rec.events));c.close()

    def test_midchunk_cancel_clears_remaining_actions_without_retreat(self):
        c,r,p,rec=fixture();c.command('start',task='L1',prompt='move');tick(c,10)
        self.assertTrue(p.started.wait(.5));c.actions.extend([[50.]*6]*8)
        c.command('cancel');tick(c,11)
        self.assertEqual(c.state,'hold');self.assertFalse(c.actions);self.assertFalse(r.sent)
        p.release.set();c.close()

    def test_new_episode_clears_old_history(self):
        c,r,p,rec=fixture();p.release.set()
        c.command('start',task='L1',prompt='move');tick(c,10)
        deadline=time.monotonic()+1
        while not c.pending.done() and time.monotonic()<deadline:time.sleep(.001)
        c.command('stop');tick(c,11)
        c.command('recover',operator_confirmed=True);tick(c,12)
        c.command('start',task='CW',prompt='rotate');tick(c,900)
        history,mask,t=c.history({'index':900})
        self.assertEqual([f['index'] for f in history],[900]*4)
        self.assertEqual(mask,[True,False,False,True]);self.assertEqual(t,0);c.close()

    def test_stale_joint_state_and_camera_fail_closed(self):
        for stale in ('state','camera'):
            c,r,p,_=fixture();c.state='human';now=time.monotonic_ns()
            obs={'time_ns':now-200_000_000 if stale=='state' else now,'follower':[0.]*6,'leader':[0.]*6}
            frame={'index':0,'time_ns':now-200_000_000 if stale=='camera' else now}
            c.tick(obs,frame,now)
            self.assertEqual(c.state,'fault');self.assertFalse(r.sent);c.close()

    def test_transient_bus_busy_is_not_an_expert_action(self):
        from hardware_adapter import TransientBusBusy
        c,r,p,rec=fixture();c.state='human'
        def busy(target):raise TransientBusBusy('read collision')
        r.write_target=busy;tick(c)
        self.assertEqual(c.state,'human')
        self.assertIsNone(rec.samples[-1]['dispatched']);self.assertFalse(r.sent)
        c.motor_busy_since=time.monotonic_ns()-200_000_000;tick(c,1)
        self.assertEqual(c.state,'fault')
        self.assertTrue(any(e.get('reason')=='motor_bus_busy_timeout' for e in rec.events));c.close()


class DataTests(unittest.TestCase):
    def make_session(self, root, sample_end=20, failed=False):
        from PIL import Image
        root=Path(root);(root/'frames').mkdir()
        frames=[];samples=[]
        for i in range(25):
            paths={}
            for cam in ('side','wrist'):
                path=f'frames/{i}_{cam}.png';Image.new('RGB',(8,8),(i,20,40)).save(root/path);paths[cam]=path
            frames.append({'index':i,'time_ns':1_000_000_000+i*33_333_333,'images':paths})
            if i<sample_end:
                source='policy' if i<2 else 'human'
                samples.append({'time_ns':frames[-1]['time_ns']+100,'episode_id':'e','frame_id':i,'source':source,'follower':[0.]*6,'leader':[0.]*6,'desired':[0.]*6,'dispatched':[0.]*6})
        events=[{'event':'episode_start','time_ns':999_999_999,'episode_id':'e','task':'L1','prompt':'move','checkpoint':{'sha256':'x'}},
                {'event':'takeover','time_ns':1_033_333_333,'episode_id':'e','reason':'miss'},
                {'event':'task_complete','time_ns':1_700_000_000,'episode_id':'e','outcome':'human_success'}]
        if failed:events.append({'event':'task_cancelled','time_ns':1_710_000_000,'episode_id':'e','outcome':'failed'})
        events.append({'event':'episode_end','time_ns':1_900_000_000,'episode_id':'e','returned_to_standby':False})
        for name,rows in [('frames',frames),('samples',samples),('events',events)]:
            (root/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (root/'closed.json').write_text('{}')
        return root

    def test_failed_human_episode_is_not_exported(self):
        from dataset import export
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d,failed=True)
            result=export(root,root/'out.jsonl')
            self.assertEqual(result['expert_windows'],0)

    def test_future_without_continuous_human_coverage_is_masked(self):
        from dataset import export
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d,sample_end=3)
            export(root,root/'out.jsonl')
            rows=[json.loads(x) for x in (root/'out.jsonl').read_text().splitlines()]
            self.assertTrue(rows)
            self.assertTrue(all(not any(r['future_mask']) for r in rows))

    def test_truncated_image_rejected(self):
        from dataset import check
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d)
            (root/'frames/3_side.png').write_bytes(b'\x89PNG\r\n\x1a\nFAKE')
            self.assertFalse(check(root)['passed'])

    def test_human_recovery_is_not_autonomous_success(self):
        from dataset import statistics
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d)
            result=statistics(root);group=result['groups'][0]
            self.assertEqual(group['autonomous_successes'],0)
            self.assertEqual(group['recovery_successes'],1)
            self.assertEqual(group['takeovers'],1)
            self.assertFalse(group['returned'])

    def test_commissioning_does_not_enter_success_rate_denominators(self):
        from dataset import statistics
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d)
            original=statistics(root)
            events=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
            commissioning=[]
            for event in events:
                event=dict(event,episode_id='commission')
                if event['event']=='episode_start':event['commissioning']=True
                if event['event']=='task_complete':event['outcome']='invalid'
                commissioning.append(event)
            (root/'events.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in events+commissioning))
            result=statistics(root)
            self.assertEqual(result['groups'],original['groups'])
            self.assertEqual(result['commissioning_episodes_excluded'],1)
            self.assertEqual(result['durations_seconds'],original['durations_seconds'])
            (root/'events.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in commissioning))
            result=statistics(root)
            self.assertEqual(result['groups'],[])
            self.assertEqual(result['commissioning_episodes_excluded'],1)
            self.assertGreater(result['total_recording_seconds'],0)

    def test_action_and_future_never_cross_scripted_boundary(self):
        from dataset import export
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d)
            samples=[json.loads(s) for s in (root/'samples.jsonl').read_text().splitlines()]
            for row in samples:
                if row['frame_id']>=10:row['source']='scripted'
            (root/'samples.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in samples))
            export(root,root/'out.jsonl')
            rows=[json.loads(s) for s in (root/'out.jsonl').read_text().splitlines()]
            self.assertTrue(rows)
            for row in rows:
                self.assertLess(row['frame_index'],10)
                self.assertLessEqual(sum(row['action_mask']),10-row['frame_index'])
                self.assertFalse(any(row['future_mask']))
            self.assertEqual(rows[0]['history'][0],0) # Policy prefix remains valid observation.

    def test_interrupted_journal_is_preserved_and_partial_lines_rejected(self):
        from dataset import check,export
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d);(root/'closed.json').unlink()
            events=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
            (root/'events.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in events if s['event']!='episode_end'))
            result=check(root)
            self.assertTrue(result['unclean_shutdown']);self.assertEqual(result['interrupted_episodes'],['e'])
            with (root/'samples.jsonl').open('a') as stream:stream.write('{"partial":')
            self.assertFalse(check(root)['passed'])
            with self.assertRaises(ValueError):export(root,root/'out.jsonl')
            self.assertTrue((root/'frames/0_side.png').exists())

    def test_interrupted_episode_requires_review_before_expert_export(self):
        from dataset import export
        with tempfile.TemporaryDirectory() as d:
            root=self.make_session(d);(root/'closed.json').unlink()
            events=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
            (root/'events.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in events if s['event']!='episode_end'))
            result=export(root,root/'out.jsonl')
            self.assertEqual(result['expert_windows'],0)

    def test_recorder_queue_overflow_is_bounded_and_explicit(self):
        import queue
        from recording import Recorder as RealRecorder
        recorder=object.__new__(RealRecorder);recorder.error=None;recorder.queue=queue.Queue(1)
        recorder.event({'event':'first'})
        began=time.monotonic()
        with self.assertRaises(RuntimeError):recorder.sample({'event':'full'})
        self.assertLess(time.monotonic()-began,.1);self.assertIn('queue full',recorder.error)


class GateTests(unittest.TestCase):
    def test_inventory_and_mock_never_authorize_physical_policy(self):
        from hardware_adapter import verify_gate
        self.assertFalse(verify_gate({'motion_authorized':False}))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json'
            for kind in ('mock','read_only_environment_inventory'):
                p.write_text(json.dumps({'kind':kind,'checkpoint_sha256':'test','thor_inference_passed':True}))
                config={'motion_authorized':True,'motion_mode':'policy','real_validation_report':str(p),'checkpoint_sha256':'test'}
                deploy={'controller':{'motion_mode':'policy','checkpoint':{'sha256':'test'}},'policy':{'checkpoint_sha256':'test'}}
                with self.assertRaises((ValueError,KeyError)):verify_gate(config,deploy)


class LiveLoopTests(unittest.TestCase):
    def test_blocked_camera_does_not_block_control_stop(self):
        import sys,types,socket
        from cli import run
        from mock_adapter import factory
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=json.loads((Path(__file__).parent/'mock.json').read_text())
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));cfg['control_port']=sock.getsockname()[1]
            cfg['factory']='_review_blocked_camera:factory';cfg['min_free_gib']=0
            cfg['controller']['camera_max_age_ms']=60
            devices=factory(cfg);camera=devices['camera'];release=threading.Event();reads=[0]
            class BlockedCamera:
                def read(self):
                    reads[0]+=1
                    if reads[0]>1:release.wait(5)
                    return camera.read()
                def close(self):camera.close()
            devices['camera']=BlockedCamera()
            module=types.ModuleType('_review_blocked_camera');module.factory=lambda config:devices
            sys.modules[module.__name__]=module
            path=root/'cfg.json';path.write_text(json.dumps(cfg))
            began=time.monotonic()
            try:run(path,root/'session',seconds=.25)
            finally:release.set();sys.modules.pop(module.__name__,None)
            self.assertLess(time.monotonic()-began,4)
            events=[json.loads(x) for x in (root/'session/events.jsonl').read_text().splitlines()]
            self.assertTrue(any(e.get('reason')=='camera_stale' for e in events))
            self.assertTrue(any(e['event']=='shutdown_io_timeout' for e in events))

if __name__=='__main__':unittest.main()
