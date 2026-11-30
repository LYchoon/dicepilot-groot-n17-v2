import sys
from pathlib import Path
sys.path.insert(0,'/rl/bc15000/nft')
import numpy as np
import torch
import full_head as module
from unittest.mock import patch
# Run the actual update/reduction with a scalar head and synthetic GPU tensors.
def run(outcomes, invalid_tail=0., long_failure=False):
    f=module.FullHead.__new__(module.FullHead)
    f.net=torch.nn.Linear(1,1,bias=False,device='cuda')
    f.net.weight.data.zero_()
    f.opt=torch.optim.SGD(f.net.parameters(),lr=.1)
    rows=[]
    for repeat in range(2):
        for j in range(2 if long_failure else 1):
            elapsed=np.array([3,8,0,0]) if j==0 else np.array([0,8,0,0])
            clean=torch.zeros(4,8,6)
            clean[0]=1
            clean[1]=-1
            clean[0,3:]=invalid_tail
            zero=torch.zeros_like(clean)
            rows.append((repeat,elapsed,({},{"action":clean},zero,torch.zeros(4),zero,zero)))
    def fake(net,features,data,noisy,t):
        return net.weight.view(1,1,1).expand(4,8,6)
    with patch.object(module,'velocity',fake):
        n=f.update(rows,outcomes)
    return n,float(f.net.weight.item())
wins=np.array([[True,False,False,False]]*2)
n,match=run(wins)
assert n==1 and match>0
assert abs(run(wins,1000)[1]-match)<1e-6
assert abs(run(wins,long_failure=True)[1]-match)<1e-6
assert run(~wins)[1]<0
assert run(np.zeros_like(wins))==(0,0.)
print('PASS positive/negative direction, partial-chunk masking, episode-length weighting, ties/no update',flush=True)
