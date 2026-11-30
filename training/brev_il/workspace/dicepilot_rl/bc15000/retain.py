import json,os,sys
from pathlib import Path
root=Path('/rl/bc15000')
weights=root/'weights'
step=int(sys.argv[1])
def link(source,dest):
    tmp=dest.with_suffix('.link')
    tmp.unlink(missing_ok=True)
    os.link(source,tmp)
    tmp.replace(dest)
scores={}
for k in range(11000,step+1,1000):
    r=json.loads((root/f'validation50-epoch-{k}.json').read_text())
    assert r['n']==50 and r['epoch']==k
    scores[k]=r['successes']
best=max(scores,key=scores.get)
if best == step:
    link(weights/"last.pt",weights/"best.pt")
    link(weights/f"candidate-{step}.pt",weights/"best-policy.pt")
assert (weights/"best.pt").exists() and (weights/"best-policy.pt").exists()
for k in scores:
    if k<step: (weights/f'candidate-{k}.pt').unlink(missing_ok=True)
print('BC_VALIDATED',step,scores[step],best,scores[best],flush=True)

from decline import decision
record=decision(root,step)
print("BC_EARLY_STOP_CHECK",record,flush=True)
if record["consecutive_declines"]>=3:
    assert (weights/f"candidate-{step}.pt").is_file() and (weights/"last.pt").is_file()
    target=root/"switch-to-nft.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(record))
    temp.replace(target)
    (root/f"done-{step}").touch()
    # Exit the live BC loop, including launchers started before this rule existed.
    # Its retry supervisor reads the durable decision and launches NFT directly.
    raise SystemExit(75)
