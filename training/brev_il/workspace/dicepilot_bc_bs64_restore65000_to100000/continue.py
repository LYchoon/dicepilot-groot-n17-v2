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
assert budget['total_steps'] in (120000,150000,200000,240000,250000)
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
        head_parameters=set(heads.parameters())
        action_only=ck.get('supervision',{}).get('semantic') is False
        optimizer_origin_step=ck.get('optimizer_origin_step',0)
        assert all(int(v['step']) == (86000 if action_only and param in head_parameters else ck['step']-optimizer_origin_step)
                   for param,v in opt.state.items()), 'Optimizer step mismatch (active policy vs frozen auxiliary heads)'
        if optimizer_origin_step:
            assert optimizer_origin_step==100000
            assert not any(param in head_parameters for param in opt.state)
        if ck['step']==100000 and optimizer_origin_step==0:
            opt.state.clear()
            optimizer_origin_step=100000
            assert len(opt.state)==0
            print('OPTIMIZER_RESET_AT_100000: Adam moments and local update counters cleared; LR/scheduler preserved',flush=True)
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
                              total_step_budget=budget['total_steps'],optimizer_origin_step=optimizer_origin_step,optimizer_update_step=ck['step']-optimizer_origin_step)),flush=True)''')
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
                microbatch=microbatch,gradient_accumulation_steps=64//microbatch,
                phase=phase['name'],new_sampled_chunks=sum(exposure.values()),
                lr=[g['lr'] for g in opt.param_groups])),flush=True)''')
replace('ck = dict(step=step, weights=weights, policy=named, heads=heads.state_dict(),',
        'ck = dict(step=step, weights=weights, policy=named, heads=heads.state_dict(), phase=phase, exposure=dict(exposure), budget=budget,')
replace('''            # A validation worker can read the policy-only candidate independently of training.
            candidate = output / f"candidate-{step}.pt"
            torch.save(named, candidate.with_suffix(".tmp"))
            os.replace(candidate.with_suffix(".tmp"), candidate)''','''            if step==steps and (step%5000==0 or step==budget['training_stop_step']):
                candidate=output/f'candidate-{step}.pt'
                torch.save(named,candidate.with_suffix('.tmp'))
                os.replace(candidate.with_suffix('.tmp'),candidate)''')

replace('ck = torch.load(last, map_location="cpu", weights_only=False)',
        'ck = torch.load(last, map_location="cpu", mmap=True, weights_only=False)')




replace('default=8, type=int','default=4, type=int')

# Action-only phase begins at a complete saved boundary; keep optimizer groups intact.
replace('from v2_model import compute_losses, load_models', '''from v2_model import load_models
def compute_losses(policy, processor, heads, teachers, items):
    inputs = processor.collator(items)["inputs"]
    obs, actions = policy.prepare_input(inputs)
    features = policy.backbone(obs)
    action = policy.action_head(features, actions)["loss"]
    zero = action.detach().new_zeros(())
    return action, zero, zero, features.backbone_features
''')
replace('        start, weights = ck["step"], ck["weights"]', '''        start, weights = ck["step"], ck["weights"]
        assert start >= 86000, "Action-only phase requires saved step 86000"
        assert weights is not None
        if start == 86000:
            archive=output.parent/'pre_action_only_step86000.pt'
            if not archive.exists():
                os.link(last,archive)
        heads.requires_grad_(False)
        print('ACTION_ONLY_PHASE',start+1,'auxiliary_gradients_disabled',flush=True)
''')
replace('loss = a + weights[0]*g + weights[1]*s', 'loss = a')
replace("phase=phase['name'],new_sampled_chunks=", "auxiliary_supervision=False,phase=phase['name'],new_sampled_chunks=")
replace('ck = dict(step=step, weights=weights,', "ck = dict(step=step, optimizer_origin_step=optimizer_origin_step, supervision={'action':True,'semantic':False,'depth':False,'first_step':86001}, weights=weights,")

exec(compile(source,'/work/code/v2_train.py','exec'),{'__name__':'__main__'})
