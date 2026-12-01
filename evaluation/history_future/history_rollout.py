"""Per-environment 30 Hz history for the existing eight-action RPC evaluator."""
from collections import deque
from unittest.mock import patch
import io
import numpy as np
from PIL import Image
import torch
from gr00t.data.types import VLAStepData
from history_inputs import make_item


class HistoryRollout:
    def __init__(self,policy,processor):
        self.policy=policy.eval();self.processor=processor;processor.eval()
        policy.action_head.num_inference_timesteps=4
        self.frames=None

    def reset(self,n,seeds=None):
        self.frames=[deque(maxlen=3) for _ in range(n)]
        self.initial=[None]*n
        self.ticks=np.zeros(n,dtype=np.int64)
        self.active=np.ones(n,dtype=bool)
        self.generators=None if seeds is None else [torch.Generator(device='cuda').manual_seed(int(seed)) for seed in seeds]
        if seeds is not None:assert len(seeds)==n

    def advance(self,elapsed,done):
        elapsed=np.asarray(elapsed);done=np.asarray(done,dtype=bool)
        assert elapsed.shape==self.ticks.shape and done.shape==self.active.shape
        assert np.all((elapsed==8)|done|~self.active), 'Active chunk length changed; need frame-level observations'
        self.ticks+=elapsed
        self.active &= ~done

    @torch.inference_mode()
    def action(self,obs,collect=False):
        states,cameras,instructions=obs
        n=len(states)
        if self.frames is None:self.reset(n)
        assert len(self.frames)==n
        ids=np.flatnonzero(self.active)
        output=np.zeros((n,8,6),dtype=np.float32)
        for i in ids:
            views=[]
            for cam in ('side','wrist'):
                value=cameras[cam][i]
                if isinstance(value,bytes):value=np.asarray(Image.open(io.BytesIO(value)).convert('RGB'))
                views.append(torch.as_tensor(np.asarray(value).copy()).permute(2,0,1))
            frame=torch.stack(views);t=int(self.ticks[i])
            if self.initial[i] is None:
                assert t==0
                self.initial[i]=frame
            if not self.frames[i] or self.frames[i][-1][0]!=t:self.frames[i].append((t,frame))
            else:self.frames[i][-1]=(t,frame)
            by_time=dict(self.frames[i]);history=[self.initial[i]]
            for delta in (16,8):
                if t<delta:history.append(self.initial[i])
                else:
                    assert t-delta in by_time, (t,delta,list(by_time))
                    history.append(by_time[t-delta])
            history.append(frame)
            row=dict(images=torch.stack(history),state=np.asarray(states[i],np.float32),actions=np.zeros((16,6),np.float32),injected=np.zeros(16,bool),t=t,length=t+17,instruction=instructions[i])
            item,_,spec=make_item(self.processor,row)
            vi,ai=self.policy.prepare_input(self.processor.collator([item])['inputs']);ai.pop('action',None)
            counts=self.policy.history_identity.mask_inputs(vi,[spec],self.policy.backbone.model.config.image_token_id)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                features=self.policy.history_identity(self.policy.backbone(vi),counts,[spec])
                if self.generators is None:
                    normalized=self.policy.action_head.get_action(features,ai)['action_pred']
                else:
                    original_randn=torch.randn
                    def episode_noise(*args,**kwargs):
                        shape=kwargs.get('size')
                        if shape is not None and len(shape)==3 and shape[0]==1 and 'generator' not in kwargs:
                            # Exactly the original fixed50 per-case draw shape and
                            # generator; batching does not change its RNG stream.
                            return original_randn(size=shape[1:],dtype=kwargs['dtype'],device=kwargs['device'],generator=self.generators[i]).unsqueeze(0)
                        return original_randn(*args,**kwargs)
                    with patch.object(torch,'randn',episode_noise):
                        normalized=self.policy.action_head.get_action(features,ai)['action_pred']
            state=np.asarray(states[i],np.float32)[None,None]
            state_dict={'single_arm':state[...,:5],'gripper':state[...,5:]}
            # Use the same native embodiment default as training VLAStepData.
            message=VLAStepData(images={},states={k:v[0] for k,v in state_dict.items()},actions={},text=instructions[i])
            decoded=self.processor.decode_action(normalized.float().cpu().numpy(),message.embodiment,state_dict)
            commands=np.concatenate([decoded['single_arm'],decoded['gripper']],axis=-1)[0,:8]
            assert commands.shape==(8,6) and np.isfinite(commands).all()
            output[i,:,:5]=commands[:,:5].clip(-100,100);output[i,:,5]=commands[:,5].clip(0,100)
        return output,None
