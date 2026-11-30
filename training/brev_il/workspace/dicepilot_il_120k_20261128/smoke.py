"""Decode all new task types with original processor and verify both teacher losses."""
import json
from pathlib import Path
import numpy as np
import torch
from v2_batches import samples
from v2_model import load_models,compute_losses

root=Path('/il')
rows=json.loads((root/'episodes.json').read_text())[1140:]
selected={}
for row in rows:
    selected.setdefault(row['augmentation_dataset'],row)
assert len(selected)==8
policy,processor,heads,teachers=load_models(json.loads(Path('v2_statistics.json').read_text()))
ck=torch.load(root/'weights/last.pt',map_location='cpu',mmap=True,weights_only=False)
assert ck['step']==15000
assert not policy.load_state_dict(ck['policy'],strict=False).unexpected_keys
heads.load_state_dict(ck['heads'])
del ck
items=[]
for row in selected.values():
    items.extend(samples(row,np.asarray([row['length']//2]),processor))
assert len(items)==8
with torch.autocast('cuda',dtype=torch.bfloat16):
    a,g,s,_=compute_losses(policy,processor,heads,teachers,items)
assert all(torch.isfinite(v) for v in (a,g,s))
report=dict(tasks=list(selected),teacher_tasks=list(selected)[:2],samples=len(items),action=float(a),depth=float(g),semantic=float(s),
            no_optimizer_update=True,peak_gib=torch.cuda.max_memory_allocated()/2**30)
(root/'smoke.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
