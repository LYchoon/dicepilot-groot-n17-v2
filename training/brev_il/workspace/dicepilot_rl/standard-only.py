import io,json,time
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from PIL import Image
root=Path('/rl')
def measure(tag,obs):
    for c in ('side','wrist'):
        img=Image.open(io.BytesIO(obs[1][c][0])).convert('RGB'); img.save(root/f'q-{tag}-{c}.png')
        x=np.array(img,dtype=np.float32)
        gray=x.mean(-1)
        ref=np.array(Image.open(root/f'rt-ref-{c}.png').convert('RGB'),dtype=np.float32)
        grad=np.mean([np.abs(np.diff(gray,axis=axis)).mean() for axis in (0,1)])
        print(tag,c,'neighbor_diff',round(float(grad),3),'mae',round(float(np.abs(x-ref).mean()),3),flush=True)
conn=Client('/rl/single-standard/env.sock',family='AF_UNIX')
conn.send(('reset',('validation',18370,0))); obs,labels=conn.recv(); measure('standard',obs)
