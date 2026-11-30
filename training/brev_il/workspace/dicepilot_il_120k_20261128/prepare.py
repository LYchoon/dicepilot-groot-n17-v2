"""CPU preflight and immutable hard links to the original full BC15000 checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import torch

root = Path('/il')
origin = Path('/rl/bc15000/weights')
rows = json.loads((root/'episodes.json').read_text())
original = json.loads(Path('/work/code/episodes.json').read_text())
assert rows[:len(original)] == original, 'Original examples or heldout splits changed'
assert len(rows) == 3140
assert sum(x['split']=='train' for x in rows) == 2888
assert sum(x['split']=='validation' for x in rows) == 143
assert sum(x['split']=='test' for x in rows) == 109
assert all(x['split']=='train' for x in rows[len(original):])
assert set(x['source'] for x in rows) == {'l12','rot','l3'}
assert len({(x['source'],x['episode']) for x in rows}) == len(rows)
for row in rows:
    assert Path(row['file']).is_file()
    assert all(Path(camera[0]).is_file() for camera in row['cameras'].values())
ck = torch.load(origin/'last.pt', mmap=True, map_location='cpu', weights_only=False)
assert ck['step'] == 15000
assert all(key in ck for key in ['policy','heads','optimizer','scheduler','weights','sampler','cuda_rng'])
candidate = torch.load(origin/'candidate-15000.pt', mmap=True, map_location='cpu', weights_only=True)
assert ck['policy'].keys() == candidate.keys()
assert all(torch.equal(v, candidate[k]) for k,v in ck['policy'].items())
assert any(k.startswith('backbone.') for k in candidate)
assert all(int(v['step']) == 15000 for v in ck['optimizer']['state'].values())
(root/'weights').mkdir(exist_ok=True)
for name in ['last.pt', 'candidate-15000.pt']:
    target = root/'weights'/name
    assert target.exists(), 'Initial hard links must be made through a common host mount'
for target, source in [(root/'model',Path('/rl/kit/model')), (root/'weights/processor',Path('/work/train/processor'))]:
    if not target.is_symlink():
        target.symlink_to(source)
audit = dict(initialization='original_BC15000_full_checkpoint', origin=str(origin/'last.pt'),
             source_step=15000, source_size=(origin/'last.pt').stat().st_size,
             original_optimizer_restored=True, policy_equals_original_candidate=True,
             train=2888, validation=143, test=109,
             manifest_sha256=hashlib.sha256((root/'episodes.json').read_bytes()).hexdigest(),
             statistics_sha256=hashlib.sha256(Path('/work/code/v2_statistics.json').read_bytes()).hexdigest(),
             teacher='online_frozen_VGGT_Omega_and_CLIP_original_recipe',
             cosine_denominator=119500, effective_batch=64, microbatch=8,
             max_step=120000, added_optimizer_steps=105000,
             flow_steps=4, executed_actions=8, gaussian_exploration=False)
(root/'preflight.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit),flush=True)
