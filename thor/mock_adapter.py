"""Deterministic no-hardware devices; images contain time-varying RGB patterns."""
import time,threading
import numpy as np
import cv2

class Robot:
    def __init__(self):self.q=[0.]*6;self.leader=[0.]*6;self.writes=[];self.lock=threading.Lock()
    def read_state(self):
        with self.lock:return list(self.q)
    def read_leader(self):
        with self.lock:return list(self.leader)
    def write_target(self,q):
        with self.lock:self.q=list(q);self.writes.append(list(q));return list(q)
    def close(self):pass

class Camera:
    def __init__(self,config):self.config=config;self.i=0
    def read(self):
        now=time.monotonic_ns();self.i+=1;images={};shape={}
        for k,name in enumerate(('side','wrist')):
            h,w=self.config.get('height',64),self.config.get('width',96)
            yy,xx=np.indices((h,w));rgb=np.stack([(xx+self.i)%256,(yy+17*k)%256,np.full((h,w),self.i%256)],axis=-1).astype('uint8')
            ok,png=cv2.imencode('.png',rgb[:,:,::-1]);assert ok;images[name]=png.tobytes();shape[name]=list(rgb.shape)
        return dict(images=images,camera_timestamps_ns={k:now for k in images},shape=shape,timestamp_kind='synthetic_monotonic')
    def close(self):pass

class Policy:
    def __init__(self,config):self.config=config
    def infer(self,r):
        time.sleep(self.config.get('latency_s',.05))
        return dict(episode_id=r['episode_id'],request_id=r['request_id'],checkpoint_id=r['checkpoint_id'],actions=[[min(20.,q+.2) for q in r['state']]]*16)
    def switch_checkpoint(self,checkpoint):pass

def factory(config):return dict(robot=Robot(),camera=Camera(config.get('mock_camera',{})),policy=Policy(config.get('mock_policy',{})))
