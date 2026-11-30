"""Motor contention is different from a serial timeout; no target is replayed."""
import time,unittest
from test_review import fixture
from hardware_adapter import TransientBusBusy

class MotorContention(unittest.TestCase):
    def test_busy_skips_then_faults_at_deadline(self):
        c,r,p,rec=fixture();c.state='human'
        def busy(_):raise TransientBusBusy('bus in read')
        r.write_target=busy
        start=time.monotonic_ns()
        for delta in (0,50_000_000,110_000_000):
            now=start+delta;c.tick({'time_ns':now,'follower':[0.]*6,'leader':[1.]*6},{'index':int(delta/33333333),'time_ns':now},now)
        self.assertEqual(c.state,'fault');self.assertTrue(all(s['dispatched'] is None for s in rec.samples));self.assertFalse(r.sent)
        self.assertEqual(sum(e['event']=='motor_target_skipped' for e in rec.events),3);c.close()

    def test_serial_timeout_faults_immediately(self):
        c,r,p,rec=fixture();c.state='human'
        def timeout(_):raise TimeoutError('serial device failed')
        r.write_target=timeout;now=time.monotonic_ns()
        c.tick({'time_ns':now,'follower':[0.]*6,'leader':[1.]*6},{'index':0,'time_ns':now},now)
        self.assertEqual(c.state,'fault');self.assertEqual(r.sent,[]);c.close()

if __name__=='__main__':unittest.main()
