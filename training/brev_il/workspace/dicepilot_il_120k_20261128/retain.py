"""Retain the latest full optimizer checkpoint and best fixed-50 BC policy."""
import json
import os
import sys
from pathlib import Path
import torch
root = Path('/il')
weights = root/'weights'
reports = [json.loads(p.read_text()) for p in sorted(root.glob('validation50-epoch-*.json'))]
assert reports and all(x['n']==50 for x in reports)
best = max(reports, key=lambda x:(x['successes'],-x['epoch']))
latest = max(reports, key=lambda x:x['epoch'])
def link(source, target):
    temp = target.with_suffix('.link')
    temp.unlink(missing_ok=True)
    os.link(source,temp)
    temp.replace(target)
if (weights/f"candidate-{best['epoch']}.pt").exists():
    link(weights/f"candidate-{best['epoch']}.pt", weights/'best-policy.pt')
if best['epoch'] == latest['epoch']:
    checkpoint=torch.load(weights/'last.pt',map_location='cpu',mmap=True,weights_only=False)
    assert checkpoint['step']==best['epoch'], 'Never relabel a newer last as an older best'
    link(weights/'last.pt',weights/'best.pt')
    del checkpoint
assert (weights/'best.pt').is_file() and (weights/'best-policy.pt').is_file()
checkpoint=torch.load(weights/'best.pt',map_location='cpu',mmap=True,weights_only=False)
assert checkpoint['step']==best['epoch']
candidate=torch.load(weights/'best-policy.pt',map_location='cpu',mmap=True,weights_only=True)
assert checkpoint['policy'].keys()==candidate.keys()
assert all(torch.equal(v,candidate[k]) for k,v in checkpoint['policy'].items())
del checkpoint,candidate
for report in reports:
    if report['epoch'] != latest['epoch']:
        (weights/f"candidate-{report['epoch']}.pt").unlink(missing_ok=True)
result = dict(latest_step=latest['epoch'], latest=latest['successes']/50,
              best_step=best['epoch'], best=best['successes']/50,
              historical_BC15000=0.24)
temp=root/'selection.tmp'
temp.write_text(json.dumps(result,indent=2))
temp.replace(root/'selection.json')
print(json.dumps(result),flush=True)
if len(sys.argv)>1:
    label=sys.argv[1]
    assert label in ('phase1-25000','phase1-final')
    ck=torch.load(weights/'last.pt',map_location='cpu',mmap=True,weights_only=False)
    assert ck['step']==latest['epoch']
    for source,target in [(weights/'last.pt',weights/f'{label}.pt'),
                           (weights/f"candidate-{latest['epoch']}.pt",weights/f'{label}-policy.pt')]:
        if not target.exists():
            link(source,target)
    (root/f'{label}.json').write_text(json.dumps(dict(step=latest['epoch'],score=latest['successes']/50,phase=ck['phase']),indent=2))
