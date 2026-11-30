"""Queue one verified boundary handoff without interrupting the current worker."""
import fcntl
import json
import os
import shutil
import sys
import time
from pathlib import Path

from runtime import root, worker

recipe = Path(__file__).resolve().parent
queue_lock = (root/'extension.lock').open('w')
fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
stop = root/'STOP'
marker = 'extend_to_250000\n'
assert not stop.exists(), 'An existing stop request takes precedence'
stop.write_text(marker)
(root/'extension_pending.json').write_text(json.dumps(dict(target_total=250000, anchor_step=70000,
    status='waiting_for_current_segment', requested_at=time.time()), indent=2))
chain_lock = (root/'migration_chain.lock').open('w')
fcntl.flock(chain_lock, fcntl.LOCK_EX)
assert json.loads((root/'migration_status.json').read_text())['status'] == 'stopped_by_request'
assert stop.read_text() == marker, 'Stop request changed; leave it untouched'
worker(['-c', "import torch; c=torch.load('/il/weights/last.pt',map_location='cpu',mmap=True,weights_only=False); assert c['step']==70000; assert c['scheduler']['last_epoch']==70000; assert all(int(v['step'])==70000 for v in c['optimizer']['state'].values()); print('EXTENSION_ANCHOR_VERIFIED',c['step'])"])
backup = root/'migration/before_extension_250000'
backup.mkdir(exist_ok=False)
for name in ['budget.json','continue.py']:
    shutil.copy2(root/name, backup/name)
budget = json.loads((root/'budget.json').read_text())
assert budget['total_steps'] == 120000
budget.pop('extension_requires_budget_change', None)
budget.update(total_steps=250000, additional_steps=235000,
              schedule_extension=dict(anchor_step=70000, previous_total_steps=120000,
                                      rule='continuous cosine from saved anchor LR to zero at 250000'))
shutil.copy2(recipe/'lr_schedule.py', root/'lr_schedule.py')
shutil.copy2(recipe/'migration/continue_batch4.py', root/'continue.py')
temp = root/'budget.extension.tmp';temp.write_text(json.dumps(budget,indent=2));temp.replace(root/'budget.json')
assert stop.read_text() == marker
stop.unlink()
(root/'extension_pending.json').write_text(json.dumps(dict(target_total=250000, anchor_step=70000,
    status='activated', activated_at=time.time()), indent=2))
fcntl.flock(chain_lock, fcntl.LOCK_UN)
print('EXTENSION_ACTIVATED 70000 -> 250000', flush=True)
os.execv(sys.executable, [sys.executable, '-u', str(recipe/'resume_chain.py')])
