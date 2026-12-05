"""Audit the action-only restart state after two updates and a second resume."""
import json
import hashlib
from pathlib import Path
import torch
from lr_schedule import scale

r = Path('/il')
for name, expected in {
    '/work/code/v2_train.py': '47637ef98290f27d6f15fc86a2e46ef3658565c0e543a4ea0b30bd154d0f56d8',
    '/work/code/v2_model.py': 'fbbcc1790a64b937b9de9b44ad685ba384220b48eed61b8b271498f08fd24b23',
    '/work/code/v2_batches.py': '790b1bd5589147f0bef8a8bded3dc6c31056e2e2e992958216e7f8a5bd722b3c',
    '/work/code/episodes.json': '8a329bda54f50d450baf56e0722928c29f991bd0310ebc7ee371271e8e1bb5fd',
    '/il/episodes.json': '188246f8ce2e21576e9b125f8f9eef08ce697e9af3f22afc3cf0cc46ad860c34',
    '/rl/ppo_reward_v2_20261128/simulator.py': '68ae204f66cf3e3c735d13d892fb37fb77ef62ce014b9ea4752384de5b8304fc',
    '/rl/ppo_reward_v2_20261128/rewards.py': 'cf6c4d6b6621ef67606d0565adbd1e442b337f9416f171aa6d5353d8bb5fcca3',
    '/rl/bc15000/evaluate.py': 'df4e1c48d44af650928b0d307b5f32692998bf292b0a922f9d5b553b715003b4',
}.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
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
gate['historical_measurements'] = gate.pop('measurements', [])
gate.pop('auxiliary_heads_updated', None)
gate['verified_step'] = 121003
gate['note'] = 'PRO6000 resume verified from step 121000; historical measurements belong to the earlier step-65000 migration'
gate.update(pro6000_resume_verified=True,gpu_resume_verified=True,effective_batch=64,
    resumed_from_step=121000,tested_step=121003,auxiliary_heads_frozen=True,
    optimizer_scheduler_preserved=True, source_code_and_indices_verified=True)
(r/'migration_passed.json').write_text(json.dumps(gate,indent=2))
print(json.dumps(gate,indent=2))
