import io,json,sys,time
from multiprocessing.connection import Client
from PIL import Image
import numpy as np
sock=sys.argv[1]
c=Client(sock,family='AF_UNIX')
tick=time.monotonic()
c.send(('reset',('validation',18370,0)))
if not c.poll(90): raise TimeoutError('reset')
(obs,labels)=c.recv()
def stats(obs):
    return {k:[{'shape':a.shape, 'std':round(float(a.std()),2),'mean':round(float(a.mean()),2)} for img in images for a in [np.asarray(Image.open(io.BytesIO(img)))]] for k,images in obs[1].items()}
print(json.dumps({'reset_s':time.monotonic()-tick,'labels':labels,'camera':stats(obs)}),flush=True)
for name,frames in obs[1].items():
    open('/rl/runtime_'+name+'.jpg','wb').write(frames[0])
actions=np.repeat(np.asarray(obs[0])[:,None,:],8,axis=1)
c.send(('step',actions)); assert c.poll(90)
(o,rr,done,won,elapsed)=c.recv()
print(json.dumps({'ticks':elapsed.tolist(),'cam':stats(o)}),flush=True)
