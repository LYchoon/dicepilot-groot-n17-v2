"""Change to audited recovery data only at a completed, saved validation boundary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import torch

parser=argparse.ArgumentParser()
parser.add_argument('--step',required=True,type=int)
step=parser.parse_args().step
root=Path('/il')
source=Path('/augmentation/recovery/il_manifest_3488')
audit=json.loads((source/'summary.json').read_text())
blob=(source/'episodes.json').read_bytes()
assert audit['manifest_sha256']==hashlib.sha256(blob).hexdigest()
assert audit['all_passed'] and audit['recovery_count']==600
rows=json.loads(blob)
old=json.loads((root/'episodes.json').read_text())
assert rows[:len(old)]==old and len(rows)==len(old)+600
assert all(r['split']=='train' and r.get('recovery') for r in rows[len(old):])
assert sum(r['split']=='train' for r in rows)==3488
assert len({(r['source'],r['episode']) for r in rows})==len(rows)
assert set(r['source'] for r in rows[len(old):])=={'l12','rot','l3'}
for r in rows[len(old):]:
    assert Path(r['file']).is_file()
    assert all(Path(v[0]).is_file() for v in r['cameras'].values())
ck=torch.load(root/'weights/last.pt',map_location='cpu',mmap=True,weights_only=False)
assert ck['step']==step and step>=25000
validation=json.loads((root/f'validation50-epoch-{step}.json').read_text())
assert validation['n']==50
subprocess.run(['python3','/il/retain.py','phase1-final'],check=True)
phase=json.loads((root/'phase.json').read_text())
assert phase['name']=='success_2888'
temp=root/'episodes_recovery.tmp'
temp.write_bytes(blob)
temp.replace(root/'episodes_recovery.json')
phase=dict(name='recovery_3488',start_step=step,manifest='/il/episodes_recovery.json',
           manifest_sha256=hashlib.sha256(blob).hexdigest(),previous_manifest_sha256=phase['manifest_sha256'],
           recovery_ratio=0.2,train_episodes=3488,
           sampling='80% normal,20% recovery proposals; each uses uniform l12/rot/l3 then episode and frame',
           preceding_phase_checkpoint=f'/il/weights/phase1-final.pt')
temp=root/'phase.tmp'
temp.write_text(json.dumps(phase,indent=2))
temp.replace(root/'phase.json')
print(json.dumps(phase),flush=True)
