"""CPU-only contracts; none of these tests authorizes a physical robot."""
import copy,json,tempfile,unittest,threading
from pathlib import Path
from policy_adapter import validate_request
from hardware_adapter import verify_gate,configuration_sha256,SO101Hardware,TransientBusBusy

class Contracts(unittest.TestCase):
    def test_history_and_identity(self):
        r=dict(episode_id='e',request_id=1,checkpoint_id='abc',state=[0]*6,frame_index=20,
               history=[{'frame_index':x} for x in (0,4,12,20)],history_valid=[True]*4)
        validate_request(r,'abc')
        bad=copy.deepcopy(r);bad['history'][1]['frame_index']=3
        with self.assertRaises(ValueError):validate_request(bad,'abc')
        with self.assertRaises(ValueError):validate_request(r,'other')
        bad=copy.deepcopy(r);bad['state'][0]=float('nan')
        with self.assertRaises(ValueError):validate_request(bad,'abc')

    def test_readonly_gate(self):
        self.assertFalse(verify_gate({}))
        robot=SO101Hardware.__new__(SO101Hardware);robot.writes_enabled=False
        with self.assertRaises(PermissionError):robot.write_target([0]*6)

    def test_config_identity(self):
        config=dict(hardware={'motion_authorized':False,'motion_mode':'read_only'},cameras={'side':'id1'},controller={'max_speed':[1]*6})
        changed=copy.deepcopy(config);changed['cameras']['side']='id2'
        self.assertNotEqual(configuration_sha256(config),configuration_sha256(changed))
        changed=copy.deepcopy(config);changed['controller']['max_speed'][0]=2
        self.assertNotEqual(configuration_sha256(config),configuration_sha256(changed))

    def test_busy_read_skips_without_motor_write(self):
        class Bus:
            def __init__(self):self.sent=[]
            def sync_write(self,key,values):self.sent.append(values)
        class Device:pass
        robot=SO101Hardware.__new__(SO101Hardware)
        robot.writes_enabled=True;robot.owner=None
        robot.bus_locks={r:threading.Lock() for r in ('follower','leader')}
        dev=Device();dev.bus=Bus();robot.devices={'follower':dev}
        robot.bus_locks['follower'].acquire()
        with self.assertRaises(TransientBusBusy):robot.write_target([0]*6)
        self.assertEqual(dev.bus.sent,[])
        robot.bus_locks['follower'].release()
        robot.bus_locks['leader'].acquire()
        self.assertEqual(robot.write_target([0]*6),[0]*6)
        self.assertEqual(len(dev.bus.sent),1)
        robot.bus_locks['leader'].release()

    def test_commission_cannot_bypass_policy_gate(self):
        h=dict(motion_authorized=True,motion_mode='commissioning',onsite_calibration_confirmed=True,onsite_low_speed_confirmed=True)
        d=dict(controller=dict(motion_mode='commissioning',max_speed=[1]*6))
        self.assertTrue(verify_gate(h,d))
        d['controller']['motion_mode']='policy'
        with self.assertRaises(ValueError):verify_gate(h,d)

if __name__=='__main__': unittest.main()
