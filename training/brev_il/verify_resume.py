"""Audit the actual two-step run plus one-step resumed run before long training."""
import json
import math
from pathlib import Path

import torch

root = Path('/il')
source = torch.load(root/'migration/source-step65000.pt', map_location='cpu', mmap=True, weights_only=False)
middle = torch.load(root/'migration/step65002.pt', map_location='cpu', mmap=True, weights_only=False)
last = torch.load(root/'weights/last.pt', map_location='cpu', mmap=True, weights_only=False)
assert source['step'] == 65000 and middle['step'] == 65002 and last['step'] == 65003
for checkpoint in [middle, last]:
    step = checkpoint['step']
    assert checkpoint['scheduler']['last_epoch'] == step
    assert all(int(value['step']) == step for value in checkpoint['optimizer']['state'].values())
    expected = [base * (.5 + .5 * math.cos(math.pi * (step-500)/119500)) for base in [2e-6, 2e-5]]
    assert [group['lr'] for group in checkpoint['optimizer']['param_groups']] == expected
    assert checkpoint['phase'] == source['phase'] and checkpoint['weights'] == source['weights']
    assert checkpoint['budget']['effective_batch'] == 4 and checkpoint['budget']['microbatch'] == 4
    assert sum(checkpoint['exposure'].values()) - sum(source['exposure'].values()) == (step-65000)*4
    assert checkpoint['sampler'] != source['sampler']
    assert all(torch.isfinite(value).all() for value in checkpoint['policy'].values())
    assert any(not torch.equal(value, source['policy'][key]) for key, value in checkpoint['policy'].items())
    assert any(not torch.equal(value, source['heads'][key]) for key, value in checkpoint['heads'].items())
assert last['sampler'] != middle['sampler']
records = []
for name in ['smoke65002.log', 'smoke65003.log']:
    for line in (root/'migration'/name).read_text().splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if 'peak_allocated_gib' in record:
            records.append(record)
assert {record['step'] for record in records} == {65001, 65002, 65003}
report = dict(gpu_resume_verified=True, source_step=65000, tested_step=65003,
              effective_batch=4, added_sampled_chunks=12, measurements=records,
              optimizer_scheduler_preserved=True, auxiliary_heads_updated=True,
              note='Fixed-case simulator validation remains a separate migration gate')
(root/'migration_passed.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
