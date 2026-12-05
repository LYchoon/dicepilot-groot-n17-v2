"""Audit the action-only restart state after two updates and a second resume."""
import json
from pathlib import Path
import torch
from lr_schedule import scale

r = Path('/il')
def load(name):
    return torch.load(r/name, map_location='cpu', mmap=True, weights_only=False)

source = load('source121000.pt')
middle = load('smoke121002.pt')
last = load('weights/last.pt')
assert source['step'] == 121000
for ck, step in [(middle,121002),(last,121003)]:
    assert ck['step'] == step and ck['optimizer_origin_step'] == 100000
    assert ck['scheduler']['last_epoch'] == step
    assert all(int(v['step']) == step-100000 for v in ck['optimizer']['state'].values())
    assert [g['lr'] for g in ck['optimizer']['param_groups']] == [b*scale(step,ck['budget']) for b in [2e-6,2e-5]]
    assert ck['budget'] == source['budget']
    assert ck['budget']['effective_batch'] == 64 and ck['budget']['microbatch'] == 4
    assert ck['phase'] == source['phase'] and ck['supervision'] == source['supervision']
    assert sum(ck['exposure'].values())-sum(source['exposure'].values()) == (step-121000)*64
    assert ck['sampler'] != source['sampler']
    assert all(torch.equal(v,source['heads'][k]) for k,v in ck['heads'].items())
    assert all(torch.isfinite(v).all() for v in ck['policy'].values())
    assert any(not torch.equal(v,source['policy'][k]) for k,v in ck['policy'].items())
assert last['sampler'] != middle['sampler']
gate=json.loads((r/'migration_passed.json').read_text())
gate.update(pro6000_resume_verified=True,gpu_resume_verified=True,effective_batch=64,
    resumed_from_step=121000,tested_step=121003,auxiliary_heads_frozen=True,
    optimizer_scheduler_preserved=True)
(r/'migration_passed.json').write_text(json.dumps(gate,indent=2))
print(json.dumps(gate,indent=2))
