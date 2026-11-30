"""CPU-only structure audit of a frozen full resume checkpoint."""
import json,sys,torch
from pathlib import Path
p=Path(sys.argv[1]);out=Path(sys.argv[2])
ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
required={'policy','heads','optimizer','scheduler','step','weights','sampler','python_rng','numpy_rng','torch_rng','cuda_rng','phase','exposure','budget'}
assert required.issubset(ck),required-set(ck)
assert ck['step']==65000
steps=sorted({float(v['step']) for v in ck['optimizer']['state'].values() if 'step' in v})
assert steps==[65000.0],steps
assert ck['scheduler']['last_epoch']==65000
report=dict(step=ck['step'],keys=sorted(ck),optimizer_states=len(ck['optimizer']['state']),optimizer_steps=steps,
 scheduler=ck['scheduler'],learning_rates=[g['lr'] for g in ck['optimizer']['param_groups']],
 policy_tensors=len(ck['policy']),auxiliary_tensors=len(ck['heads']),phase=ck['phase'],budget=ck['budget'],
 exposure=ck['exposure'],sampler=ck['sampler'],rng_present=True,full_restore_on_L40S_still_required=True)
out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
