"""Explicitly calibrated LeRobot SO-101 and independent RGB camera adapters.

Connection is bus-only: no automatic calibration, torque/configuration changes,
or home motion. Motor setup/torque must be checked in person before arming.
"""
import importlib.metadata
import json
import math
import threading
import time
from pathlib import Path
from policy_adapter import sha256

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


class TransientBusBusy(Exception):
    """No command was written; controller may skip this tick without replay."""


def configuration_sha256(config):
    import copy, hashlib
    value=copy.deepcopy(config)
    hw=value.get('hardware',value)
    for key in ('real_validation_report','motion_authorized','motion_mode'):
        hw.pop(key,None)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_gate(config, deployment=None):
    if not config.get('motion_authorized',False):
        return False
    mode=config.get('motion_mode','read_only')
    controller=(deployment or {}).get('controller',{})
    if controller.get('motion_mode')!=mode:
        raise ValueError('Controller and hardware motion modes must agree')
    if mode=='commissioning':
        if config.get('onsite_calibration_confirmed') is not True or config.get('onsite_low_speed_confirmed') is not True:
            raise ValueError('Commissioning needs on-site calibration and low-speed confirmation')
        if not controller.get('max_speed'):
            raise ValueError('Commissioning requires explicitly configured low-speed limits')
        return True
    if mode!='policy':
        raise ValueError('Read-only mode cannot be motion-authorized')
    if deployment and (deployment['policy']['checkpoint_sha256']!=config['checkpoint_sha256'] or deployment['controller']['checkpoint']['sha256']!=config['checkpoint_sha256']):
        raise ValueError('Controller, policy and hardware checkpoint identities must match')
    evidence=json.loads(Path(config['real_validation_report']).read_text())
    if evidence.get('kind')!='thor_real_preflight' or evidence.get('checkpoint_sha256')!=config['checkpoint_sha256']:
        raise ValueError('Real Thor inference evidence must match this checkpoint')
    if evidence.get('configuration_sha256')!=configuration_sha256(deployment or config):
        raise ValueError('Configuration changed since on-site validation')
    probe_path=Path(evidence['inference_probe'])
    if sha256(probe_path)!=evidence['inference_probe_sha256']:
        raise ValueError('Inference probe artifact changed')
    probe=json.loads(probe_path.read_text())
    import platform
    if (probe.get('kind')!='offline_inference_probe_not_motion_authorization'
        or probe.get('machine')!='aarch64' or probe.get('host')!=platform.node()
        or probe.get('checkpoint_sha256')!=config['checkpoint_sha256']
        or probe.get('model_kind')!=(deployment or {})['policy']['kind']
        or not probe.get('samples') or probe.get('motors_opened') is not False):
        raise ValueError('A matching inference probe from this Thor is required')
    processor_dir=Path(deployment['policy']['weights_dir'])/'processor'
    processor_hashes={str(p.relative_to(processor_dir)):sha256(p) for p in processor_dir.rglob('*') if p.is_file()}
    if not processor_hashes or processor_hashes!=probe.get('processor_sha256'):
        raise ValueError('Processor or normalization changed since the Thor inference probe')
    for key in ('thor_inference_passed','joint_mapping_checked','camera_identity_checked','leader_clutch_checked','stop_checked','retreat_checked'):
        if evidence.get(key) is not True:
            raise ValueError('Missing on-site validation: '+key)
    for role in ('follower','leader'):
        if evidence.get(role+'_calibration_sha256')!=config[role]['calibration_sha256']:
            raise ValueError('On-site calibration identity mismatch')
    return True


class SO101Hardware:
    def __init__(self,config,deployment=None):
        self.config=config; self.writes_enabled=verify_gate(config,deployment); self.owner=None
        self.bus_locks={role:threading.Lock() for role in ('follower','leader')}
        timeout=config['serial_timeout_ms']
        if not 0<timeout<=20: raise ValueError('Serial timeout must be explicitly set to <=20 ms')
        if config.get('joint_names')!=list(JOINTS) or config.get('units')!='lerobot_m100_100_gripper_0_100':
            raise ValueError('An explicit model-matching joint order/normalization is required')
        if importlib.metadata.version('lerobot')!=config['lerobot_version']:
            raise ValueError('Installed LeRobot version differs from the recorded version')
        # Support both audited LeRobot layouts; never silently change unit defaults.
        try:
            from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
            from lerobot.teleoperators.so_leader import SO101Leader,SO101LeaderConfig
        except ImportError:
            from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
            from lerobot.teleoperators.so101_leader import SO101Leader,SO101LeaderConfig
        self.devices={}
        try:
            for role,cls,cfg in [('follower',SO101Follower,SO101FollowerConfig),('leader',SO101Leader,SO101LeaderConfig)]:
                entry=config[role]
                path=Path(entry['calibration_file']).resolve(strict=True)
                if sha256(path)!=entry['calibration_sha256']:
                    raise ValueError(role+' calibration hash mismatch')
                dev=cls(cfg(port=entry['port'],id=entry['id'],calibration_dir=path.parent,use_degrees=False))
                if Path(dev.calibration_fpath).resolve()!=path:
                    raise ValueError('LeRobot ID must resolve to the specified calibration file')
                self.devices[role]=dev
                if not hasattr(dev.bus,'default_timeout'):
                    raise RuntimeError('This LeRobot serial backend lacks an audited bounded timeout; do not arm it')
                dev.bus.default_timeout=timeout
                dev.bus.connect()
                if not dev.bus.is_calibrated:
                    raise ValueError(role+' hardware/file calibration mismatch; calibrate separately')
        except BaseException:
            self.close(); raise

    def _read(self,role):
        with self.bus_locks[role]:
            values=self.devices[role].bus.sync_read('Present_Position',num_retry=0)
        result=[float(values[name]) for name in JOINTS]
        if not all(math.isfinite(x) for x in result):
            raise ValueError('Nonfinite measured joint position')
        return result

    def read_state(self): return self._read('follower')
    def read_leader(self): return self._read('leader')

    def write_target(self,target):
        if not self.writes_enabled:
            raise PermissionError('Read-only hardware; complete on-site preflight before motion')
        thread=threading.get_ident()
        if self.owner is None: self.owner=thread
        if self.owner!=thread: raise RuntimeError('Only the controller thread may write motors')
        target=list(target)
        if len(target)!=6 or not all(math.isfinite(x) and -100<=x<=100 for x in target) or target[5]<0:
            raise ValueError('Controller supplied invalid normalized target')
        # No separate write path, background servo loop, home or torque action.
        # A queued read must not hold the control path waiting on a bus mutex.
        lock=self.bus_locks['follower']
        if not lock.acquire(blocking=False):
            raise TransientBusBusy('Follower read in progress; no motor command written')
        try: self.devices['follower'].bus.sync_write('Goal_Position',dict(zip(JOINTS,target)))
        finally: lock.release()
        return target

    def close(self):
        for dev in getattr(self,'devices',{}).values():
            if dev.bus.is_connected: dev.bus.disconnect(disable_torque=False)


class RGBCameras:
    def __init__(self,config):
        import cv2
        self.cv2=cv2; self.config=config; self.captures={}
        if set(config)!= {'side','wrist'}: raise ValueError('Exactly side/wrist cameras required')
        if config['side']['device']==config['wrist']['device']: raise ValueError('Cameras must be distinct')
        try:
            for name,entry in config.items():
                if entry['fps']!=30 or entry.get('color')!='RGB': raise ValueError('Expected 30 FPS RGB capture')
                cap=cv2.VideoCapture(entry['device']); self.captures[name]=cap
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,entry['width']); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,entry['height'])
                cap.set(cv2.CAP_PROP_FPS,30); cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
                if not cap.isOpened(): raise OSError('Cannot open '+name)
        except BaseException:
            self.close(); raise

    def read(self):
        images={};timestamps={};shapes={}
        for name,cap in self.captures.items():
            if not cap.grab(): raise OSError('Camera disconnected: '+name)
            timestamps[name]=time.monotonic_ns()
        for name,cap in self.captures.items():
            ok,bgr=cap.retrieve()
            entry=self.config[name]
            if not ok or bgr.shape!=(entry['height'],entry['width'],3): raise OSError('Invalid camera frame: '+name)
            # PNG stores semantic RGB pixels despite OpenCV accepting BGR here.
            ok,png=self.cv2.imencode('.png',bgr)
            if not ok: raise OSError('PNG encoding failed')
            images[name]=png.tobytes(); shapes[name]=list(bgr.shape)
        return dict(images=images,camera_timestamps_ns=timestamps,shape=shapes,
                    timestamp_kind='host_monotonic_grab_completion_not_sensor_exposure')

    def close(self):
        for cap in self.captures.values(): cap.release()


def create_robot(config): return SO101Hardware(config.get('hardware',config),config)
def create_camera(config): return RGBCameras(config.get('cameras',config))
def factory(config):
    from policy_adapter import create_policy
    mode=config['hardware'].get('motion_mode','read_only')
    if mode=='mock' or mode!=config['controller'].get('motion_mode'):
        raise ValueError('Physical factory requires matching non-mock motion modes')
    robot=create_robot(config)
    try:
        camera=create_camera(config)
        try:
            policy=create_policy(config) if config['hardware'].get('motion_mode')=='policy' else DisabledPolicy()
            return dict(robot=robot,camera=camera,policy=policy)
        except BaseException: camera.close(); raise
    except BaseException: robot.close(); raise


class DisabledPolicy:
    def infer(self,request): raise PermissionError('Policy is disabled during read-only/commissioning sessions')
    def close(self): pass
