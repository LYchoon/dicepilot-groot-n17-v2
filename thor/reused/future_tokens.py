"""FLARE-inspired query tokens with spatial targets, not future latent diffusion."""
import torch
from torch import nn


class FutureTokens(nn.Module):
    def __init__(self,width=1536):
        super().__init__()
        self.space=nn.Parameter(torch.empty(7,7,width))
        self.time=nn.Parameter(torch.empty(2,width))
        self.camera=nn.Parameter(torch.empty(2,width))
        for tensor in self.parameters():
            nn.init.normal_(tensor,std=.02)

    def forward(self,batch,dtype):
        # Order is horizon(+8,+16), camera(side,wrist), row, column.
        q=(self.space[None,None,:,:,:]+self.time[:,None,None,None,:]
           +self.camera[None,:,None,None,:])
        return q.reshape(1,196,-1).expand(batch,-1,-1).to(dtype=dtype)


def spatial_unfold(values,channels,subgrid):
    batch=values.shape[0]
    assert values.shape[1:]==(196,subgrid*subgrid*channels)
    x=values.reshape(batch,2,2,7,7,subgrid,subgrid,channels)
    return x.permute(0,1,2,7,3,5,4,6).reshape(batch,2,2,channels,7*subgrid,7*subgrid)


class FutureHeads(nn.Module):
    def __init__(self,width=1536):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.dino=nn.Linear(width,16*768)
        self.clip=nn.Linear(width,4*768)
        self.depth=nn.Linear(width,16)

    def forward(self,queries):
        assert queries.shape[1]==196
        queries=self.norm(queries)
        return dict(dino=spatial_unfold(self.dino(queries),768,4),
                    clip=spatial_unfold(self.clip(queries),768,2),
                    depth=spatial_unfold(self.depth(queries),1,4).squeeze(3))
