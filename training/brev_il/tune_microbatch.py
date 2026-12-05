"""Benchmark after a clean saved boundary, then resume without task evaluation."""
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

root = Path.home()/'workspace/dicepilot_bc_bs64_restore65000_to100000'
bench = root/'microbatch_benchmark'
bench.mkdir(exist_ok=True)
lock = (root/'migration_chain.lock').open('a')
while True:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        break
    except BlockingIOError:
        time.sleep(30)
assert (root/'STOP').read_text().strip() == 'microbatch_tuning_at_next_saved_boundary'
sys.path.insert(0, str(root/'controller'))
from runtime import worker

worker(['-c', "import torch,json; from pathlib import Path; c=torch.load('/il/weights/last.pt',map_location='cpu',mmap=True,weights_only=False); Path('/il/microbatch_benchmark/source.json').write_text(json.dumps({'step':c['step'],'optimizer_origin_step':c['optimizer_origin_step']}))"])
source = json.loads((bench/'source.json').read_text())
assert source['step'] % 1000 == 0 and source['optimizer_origin_step'] == 100000
last = root/'weights/last.pt'
identity = (last.stat().st_ino, last.stat().st_size, last.stat().st_mtime_ns)
(bench/'weights').mkdir(exist_ok=True)
if (bench/'weights/last.pt').exists():
    assert os.path.samefile(last, bench/'weights/last.pt')
else:
    os.link(last, bench/'weights/last.pt')
wrapper = '''from pathlib import Path
import sys
sys.path.insert(0, '/il')
text=Path('/il/continue.py').read_text()
text=text.replace('if step<=65010 or step==start+1 or step%10==0:', 'if True:')
marker="exec(compile(source,'/work/code/v2_train.py','exec'),{'__name__':'__main__'})"
assert text.count(marker)==1
text=text.replace(marker,"replace('        if step % 1000 == 0 or step == steps:', '        if False:')"+chr(10)+marker)
exec(compile(text,'/il/continue.py','exec'),{'__name__':'__main__'})
'''
(bench/'run.py').write_text(wrapper)
profiles=[]
candidates=[4,8,16]
for microbatch in candidates:
    logfile=bench/f'microbatch-{microbatch}.log'
    with logfile.open('w') as log:
        result=subprocess.run(['python3',str(root/'controller/runtime.py'),
            '/il/microbatch_benchmark/run.py','--output','/il/microbatch_benchmark/weights',
            '--microbatch',str(microbatch),'--steps',str(source['step']+20)],
            stdout=log,stderr=subprocess.STDOUT)
    rows=[]
    for line in logfile.read_text(errors='replace').splitlines():
        try: row=json.loads(line)
        except ValueError: continue
        if 'seconds' in row and 'step' in row: rows.append(row)
    profile=dict(microbatch=microbatch,accumulation=64//microbatch,returncode=result.returncode)
    if result.returncode:
        profile['error']=logfile.read_text(errors='replace')[-3000:]
        profiles.append(profile)
        if 'out of memory' not in profile['error'].lower():
            break
    else:
        assert len(rows)==20 and rows[-1]['step']==source['step']+20
        assert all(math.isfinite(r['action']) and math.isfinite(r['gradient_norm']) for r in rows)
        assert all(r['microbatch']==microbatch and r['gradient_accumulation_steps']==64//microbatch for r in rows)
        assert all(b['new_sampled_chunks']-a['new_sampled_chunks']==64 for a,b in zip(rows,rows[1:]))
        profile.update(median_seconds=statistics.median(r['seconds'] for r in rows[3:]),
            peak_allocated_gib=max(r['peak_allocated_gib'] for r in rows),
            peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows))
        profiles.append(profile)
        if microbatch==16 and profile['peak_reserved_gib']<65:
            candidates.append(32)
    (bench/'profiles.json').write_text(json.dumps(profiles,indent=2))
    print(json.dumps(profile),flush=True)
assert identity==(last.stat().st_ino,last.stat().st_size,last.stat().st_mtime_ns)
valid=[p for p in profiles if p['returncode']==0 and p['peak_reserved_gib']<90]
assert valid, 'No safe profile; retain STOP for diagnosis'
baseline=next(p for p in valid if p['microbatch']==4)
best=min(valid,key=lambda p:p['median_seconds'])
if best['median_seconds']>baseline['median_seconds']*.97:
    best=baseline
budget=json.loads((root/'budget.json').read_text())
budget.update(microbatch=best['microbatch'],gradient_accumulation_steps=best['accumulation'],
              effective_batch=64,validation_enabled=False)
budget['microbatch_change']=dict(first_step=source['step']+1,previous_microbatch=4,
    microbatch=best['microbatch'],effective_batch=64,optimizer_scheduler='preserved')
(root/'budget.json').write_text(json.dumps(budget,indent=2))
report=dict(source_step=source['step'],selected=best,profiles=profiles,
    benchmark_updates_discarded=True,effective_batch=64,automatic_validation=False)
(bench/'selection.json').write_text(json.dumps(report,indent=2))
(bench/'weights/last.pt').unlink()
(root/'STOP').unlink()
fcntl.flock(lock,fcntl.LOCK_UN)
with (root/'pro6000-chain.log').open('a') as log:
    p=subprocess.Popen(['python3','-u',str(root/'controller/resume_chain.py')],
        stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('RESUMED',p.pid,json.dumps(report),flush=True)
