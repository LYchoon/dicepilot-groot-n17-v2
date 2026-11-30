import json
from pathlib import Path

def streak(scores):
    count=0
    for prev,cur in zip(scores,scores[1:]):
        count=count+1 if cur<prev else 0
    return count

def decision(root, step):
    base=root.parent/'full_head_0'/'validation50-epoch-0.json'
    paths=[base]+[root/f'validation50-epoch-{s}.json' for s in range(11000,step+1,1000)]
    scores=[]
    seeds=None
    for path in paths:
        r=json.loads(path.read_text())
        cases=tuple((c['seed'],c['source'],c['episode']) for c in r['cases'])
        assert r['n']==len(set(cases))==len(cases)==50 and (seeds is None or cases==seeds)
        assert r['successes']==sum(c['won'] for c in r['cases'])
        scores.append(r['successes'])
        seeds=cases
    return dict(step=step,scores=scores,consecutive_declines=streak(scores))

if __name__=='__main__':
    assert streak([12,6,5,4])==3
    assert streak([12,6,6,5])==1
    assert streak([12,6,9,8])==1
    print(decision(Path.cwd(),11000))
