"""Verify real optimizer continuation, changed backbone/action weights, resume and evaluation."""
import json
from pathlib import Path
import statistics
import torch

root=Path('/il')
ck=torch.load(root/'weights/last.pt',map_location='cpu',mmap=True,weights_only=False)
old=torch.load('/rl/bc15000/weights/last.pt',map_location='cpu',mmap=True,weights_only=False)
assert ck['step']==15006 and old['step']==15000
assert len(ck['optimizer']['param_groups'])==2
assert all(int(v['step'])==15006 for v in ck['optimizer']['state'].values())
assert sum(ck['exposure'].values())==6*64
changes={}
for scope in ['action_head.','backbone.']:
    changed=[]
    for name,value in ck['policy'].items():
        if name.startswith(scope) and not torch.equal(value,old['policy'][name]):
            changed.append(name)
    assert changed,scope
    changes[scope]=dict(changed_tensors=len(changed),example=changed[0])
logs=(root/'chain.log').read_text(errors='replace').splitlines()
assert any('BC_RESUME 15000' in x for x in logs)
assert any('BC_RESUME 15005' in x for x in logs)
steps=[]
for line in logs:
    try:
        item=json.loads(line)
    except ValueError:
        continue
    if 15001<=item.get('step',0)<=15006 and 'action' in item:
        assert all(torch.isfinite(torch.tensor(item[k])) for k in ['action','depth','semantic','gradient_norm'])
        steps.append(item)
assert {x['step'] for x in steps}==set(range(15001,15007))
validation=json.loads((root/'mini_eval/validation50-epoch-15006.json').read_text())
assert validation['n']==4 and len(validation['cases'])==4
steady=[r['seconds'] for r in steps if r['step'] not in (15001,15006)]
seconds=statistics.median(steady)
report=dict(passed=True,step=15006,optimizer_steps_verified=True,checkpoint_resume_verified=True,
            changed_parameters=changes,eval4_successes=validation['successes'],
            steady_seconds_per_step_median=seconds,
            approximate_remaining_train_hours=(120000-15006)*seconds/3600,
            evaluation_and_save_time_excluded=True,
            peak_allocated_gib=max(r['peak_allocated_gib'] for r in steps),
            peak_reserved_gib=max(r['peak_reserved_gib'] for r in steps))
temp=root/'mini_audit.tmp'
temp.write_text(json.dumps(report,indent=2))
temp.replace(root/'mini_audit.json')
print(json.dumps(report),flush=True)
