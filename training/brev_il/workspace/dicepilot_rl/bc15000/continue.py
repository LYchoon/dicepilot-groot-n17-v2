import sys
from pathlib import Path
source=Path('v2_train.py').read_text()
old='max(0, s-500)/9500'
assert source.count(old)==1
source=source.replace(old,'max(0, s-500)/14500')
key='sched.load_state_dict(ck["scheduler"])'
assert source.count(key)==1
source=source.replace(key,key+'''
        for group, rate in zip(opt.param_groups,sched.get_lr()):
            group["lr"]=rate
        print("BC_RESUME",ck["step"],[g["lr"] for g in opt.param_groups],flush=True)''')
# Recover a policy-only export if interrupted between the two atomic saves.
source=source.replace("        del ck", """        if start == steps:
            candidate = output / f"candidate-{start}.pt"
            torch.save(ck["policy"],candidate.with_suffix(".tmp"))
            os.replace(candidate.with_suffix(".tmp"),candidate)
            return
        del ck""")
source=source.replace('if step == 1 or step % 10 == 0:', 'if step == start+1 or step % 10 == 0:')
exec(compile(source,'v2_train.py','exec'),{'__name__':'__main__'})
