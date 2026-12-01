"""Episode-local history with replayed augmentation and teacher-only futures."""
import types
import random
from dataclasses import replace
import numpy as np
import torch
from torch import nn
from gr00t.data.types import VLAStepData
from window_spec import window


def make_item(processor,row):
    spec=window(row['t'],row['length'])
    injected=torch.as_tensor(row['injected']).bool().flatten()
    spec=replace(spec,future_valid=tuple(ok and not bool(injected[:h].any()) for ok,h in zip(spec.future_valid,(8,16))))
    original=processor._get_vlm_inputs
    captured={}
    def get_inputs(self,**kwargs):
        if 'augmentation_seed' in row:
            transform=kwargs['image_transform']
            if hasattr(transform,'set_random_seed'):
                transform.set_random_seed(row['augmentation_seed'])
        # Native replay samples its transform from the first image, then applies
        # exactly that transform to every history/future frame and camera.
        result=original(**kwargs)
        frames=result['vlm_content']['images']
        assert len(frames) in (8,12)
        captured['images']=torch.stack(frames).reshape(len(frames)//2,2,*frames[0].shape)
        frames=frames[:8]
        content=[]
        for j,img in enumerate(frames):
            slot,cam=divmod(j,2)
            label=f"{('initial','history-16','history-8','current')[slot]} camera={('side','wrist')[cam]} age_seconds={spec.history_age_seconds[slot]:.6f} valid={spec.history_valid[slot]}"
            content.extend([{'type':'text','text':label},{'type':'image','image':img}])
        content.append({'type':'text','text':kwargs['language']})
        conversation=[{'role':'user','content':content}]
        return {'vlm_content':{'images':frames,'conversation':conversation,'text':self.processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=False)}}
    assert processor.use_albumentations, 'Temporal replay requires native albumentations'
    processor._get_vlm_inputs=types.MethodType(get_inputs,processor)
    def joints(a):
        a=np.asarray(a)
        return {'single_arm':a[...,:5],'gripper':a[...,5:]}
    images={cam:[x.permute(1,2,0).numpy() for x in row['images'][:,c]] for c,cam in enumerate(('side','wrist'))}
    saved_random=None
    if 'augmentation_seed' in row:
        # Older ReplayCompose and processor preprocessing both use these RNGs.
        # Isolate the entire processor call, not just its image-transform hook.
        saved_random=(random.getstate(),np.random.get_state())
        random.seed(row['augmentation_seed']);np.random.seed(row['augmentation_seed'])
    try:
        msg=VLAStepData(images=images,states=joints(np.asarray(row['state'])[None]),actions=joints(row['actions']),text=row['instruction'])
        item=processor([{'content':msg}])
    finally:
        processor._get_vlm_inputs=original
        if saved_random is not None:
            random.setstate(saved_random[0]);np.random.set_state(saved_random[1])
    item['action_mask'][:16][torch.as_tensor(row['injected']).bool()]=0
    return item,captured['images'],spec


class HistoryIdentity(nn.Module):
    def __init__(self,width=2048):
        super().__init__()
        self.role=nn.Embedding(4,width)
        self.camera=nn.Embedding(2,width)
        self.age=nn.Linear(1,width,bias=False)
        nn.init.normal_(self.role.weight,std=.01)
        nn.init.normal_(self.camera.weight,std=.01)
        nn.init.normal_(self.age.weight,std=.01)

    def mask_inputs(self,obs,specs,image_token_id):
        counts=(obs.image_grid_thw.prod(-1)//4).reshape(len(specs),8)
        for b,spec in enumerate(specs):
            indices=(obs.input_ids[b]==image_token_id).nonzero().flatten()
            assert indices.numel()==int(counts[b].sum())
            offset=0
            for j,count in enumerate(counts[b].tolist()):
                if not spec.history_valid[j//2]:
                    obs.attention_mask[b,indices[offset:offset+count]]=0
                offset+=count
        return counts

    def forward(self,features,counts,specs):
        x=features.backbone_features.clone()
        for b,spec in enumerate(specs):
            indices=features.image_mask[b].nonzero().flatten()
            assert indices.numel()==int(counts[b].sum())
            offset=0
            for j,count in enumerate(counts[b].tolist()):
                slot,cam=divmod(j,2)
                identity=self.role.weight[slot]+self.camera.weight[cam]+self.age(x.new_tensor([[spec.history_age_seconds[slot]]]).to(self.age.weight.dtype))[0]
                x[b,indices[offset:offset+count]]+=identity.to(x.dtype)
                offset+=count
        features.backbone_features=x
        return features
