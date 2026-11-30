"""Reuse original BC with phase bookkeeping and a longer cosine schedule."""
from pathlib import Path

source=Path('/work/code/v2_train.py').read_text()
def replace(old,new):
    global source
    assert source.count(old)==1,old
    source=source.replace(old,new)

replace('from v2_batches import samples', '''from v2_batches import samples
import hashlib
import time
from collections import Counter
phase=json.loads(Path('/il/phase.json').read_text())
budget=json.loads(Path('/il/budget.json').read_text())
assert budget['total_steps'] in (120000,240000,250000)
manifest=Path(phase['manifest'])
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==phase['manifest_sha256']
''')
replace('Path("episodes.json")','manifest')
replace('    policy, processor, heads, teachers = load_models', '''    normal=[[r for r in pool if not r.get('recovery',False)] for pool in by_source]
    recovery=[[r for r in pool if r.get('recovery',False)] for pool in by_source]
    assert all(normal)
    if phase['recovery_ratio']:
        assert all(recovery)
    exposure=Counter()
    policy, processor, heads, teachers = load_models''')
replace('max(0, s-500)/9500',"max(0, s-500)/(budget['total_steps']-500)")
replace('lambda s: min(1, (s+1)/500) *\n                                             (.5+.5*math.cos(math.pi*max(0, s-500)/(budget[\'total_steps\']-500)))',
        "lambda s: __import__('lr_schedule').scale(s, budget)")
replace('sched.load_state_dict(ck["scheduler"])','''sched.load_state_dict(ck["scheduler"])
        previous_lr=[g['lr'] for g in opt.param_groups]
        sched.base_lrs=[2e-6,2e-5]
        for group, rate in zip(opt.param_groups,sched.base_lrs):
            group['initial_lr']=rate
        for group, rate in zip(opt.param_groups, sched.get_lr()):
            group['lr']=rate
        assert previous_lr == [g['lr'] for g in opt.param_groups], 'Resume changed learning rates'
        assert sched.last_epoch == ck['step'], 'Scheduler step mismatch'
        assert all(int(v['step']) == ck['step'] for v in opt.state.values()), 'Optimizer step mismatch'
        if 'phase' in ck:
            previous=ck['phase']
            if previous['manifest_sha256'] != phase['manifest_sha256']:
                assert ck['step']==phase['start_step'], 'Phase may change only at its saved boundary'
                assert phase['previous_manifest_sha256']==previous['manifest_sha256']
        else:
            assert ck['step']==15000 and phase['name']=='success_2888'
        exposure.update(ck.get('exposure',{}))
        print('BC_RESUME',ck['step'],[g['lr'] for g in opt.param_groups],flush=True)
        print(json.dumps(dict(previous_lr=previous_lr,new_lr=[g['lr'] for g in opt.param_groups],
                              total_step_budget=budget['total_steps'],optimizer_step_preserved=ck['step'])),flush=True)''')
replace('        del ck','''        assert 15000 <= start <= steps <= budget['total_steps']
        if start==steps:
            candidate=output/f'candidate-{start}.pt'
            torch.save(ck['policy'],candidate.with_suffix('.tmp'))
            os.replace(candidate.with_suffix('.tmp'),candidate)
            return
        del ck''')
replace('    for step in range(start + 1, steps + 1):','''    torch.cuda.reset_peak_memory_stats()
    for step in range(start + 1, steps + 1):
        torch.cuda.synchronize()
        step_started=time.monotonic()''')
replace('''                pool = by_source[rng.integers(3)]
                row = pool[rng.integers(len(pool))]
                times = rng.integers(row["length"], size=min(4, microbatch-len(items)))
                items.extend(samples(row, times, processor))''','''                recovered=bool(phase['recovery_ratio'] and rng.random()<phase['recovery_ratio'])
                pool=(recovery if recovered else normal)[rng.integers(3)]
                row=pool[rng.integers(len(pool))]
                times=rng.integers(row['length'],size=min(4,microbatch-len(items)))
                added=samples(row,times,processor)
                key=f"{phase['name']}|{int(recovered)}|{row['source']}"
                exposure[key]+=len(added)
                items.extend(added)''')
replace('''        if step == 1 or step % 10 == 0:
            print(json.dumps(dict(step=step, action=logs[0], depth=logs[1], semantic=logs[2], gradient_norm=float(norm))), flush=True)''','''        torch.cuda.synchronize()
        if step<=65010 or step==start+1 or step%10==0:
            print(json.dumps(dict(step=step,action=logs[0],depth=logs[1],semantic=logs[2],
                gradient_norm=float(norm),seconds=time.monotonic()-step_started,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                phase=phase['name'],new_sampled_chunks=sum(exposure.values()),
                lr=[g['lr'] for g in opt.param_groups])),flush=True)''')
replace('ck = dict(step=step, weights=weights, policy=named, heads=heads.state_dict(),',
        'ck = dict(step=step, weights=weights, policy=named, heads=heads.state_dict(), phase=phase, exposure=dict(exposure), budget=budget,')
replace('''            # A validation worker can read the policy-only candidate independently of training.
            candidate = output / f"candidate-{step}.pt"
            torch.save(named, candidate.with_suffix(".tmp"))
            os.replace(candidate.with_suffix(".tmp"), candidate)''','''            if step==steps:
                candidate=output/f'candidate-{step}.pt'
                torch.save(named,candidate.with_suffix('.tmp'))
                os.replace(candidate.with_suffix('.tmp'),candidate)''')
replace('if 64 % microbatch:','if 4 % microbatch:')
replace('ck = torch.load(last, map_location="cpu", weights_only=False)',
        'ck = torch.load(last, map_location="cpu", mmap=True, weights_only=False)')
replace('Microbatch must divide effective batch 64','Microbatch must divide effective batch 4')
replace('range(64 // microbatch)','range(4 // microbatch)')
replace('(loss * microbatch/64).backward()','(loss * microbatch/4).backward()')
replace('item()*microbatch/64 for v','item()*microbatch/4 for v')
replace('default=8, type=int','default=4, type=int')
exec(compile(source,'/work/code/v2_train.py','exec'),{'__name__':'__main__'})
