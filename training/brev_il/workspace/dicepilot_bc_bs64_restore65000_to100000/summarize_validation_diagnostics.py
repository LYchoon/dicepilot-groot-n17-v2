import json
import sys
from pathlib import Path
from collections import defaultdict,Counter
r=Path(__file__).resolve().parent
step=int(sys.argv[1])
path=Path.home()/f'workspace/dicepilot_rl/ppo_reward_v2_20261128/diagnostic-{step}.jsonl'
groups=defaultdict(list)
for line in path.open():
 v=json.loads(line)
 if v['case']['task']!='S0':groups[(v['case']['task'],v['case']['seed'])].append(v)
keys=['flat','at_rest','released','others_ok','in_zone','face_ok','front_ok','in_slot','yaw_ok','on_mat','turn_ok']
result=[]
for (task,seed),rows in groups.items():
 # Padded simulator environments can duplicate the same case/tick.
 unique={v['tick']:v for v in rows}; rows=[unique[t] for t in sorted(unique)]
 streak=maximum=0
 for v in rows:
  rep=v['report']; ok=all(rep[k] for k in keys if k in rep and k!='released')
  streak=streak+1 if ok else 0;maximum=max(maximum,streak)
 rep=rows[-1]['report']
 distances=[v['report']['grip_dist_mm'] for v in rows if 'grip_dist_mm' in v['report']]
 rep=dict(rep)
 rep['minimum_grip_dist_mm_during_episode']=min(distances) if distances else None
 result.append(dict(task=task,seed=seed,passes_without_release_15ticks=maximum>=15,max_without_release_streak=maximum,final_failed=[k for k in keys if k in rep and not rep[k]],final_report=rep))
assert len(result)==45,len(result)
full=json.loads((r/f'validation50-epoch-{step}.json').read_text())
won={(v['task'],v['seed']):v['won'] for v in full['cases']}
for v in result:v['won']=won[v['task'],v['seed']]
out={'step':step,'n':45,'full_successes':sum(v['won'] for v in result),'without_release_successes':sum(v['passes_without_release_15ticks'] for v in result),'potential_release_only_failures':sum(not v['won'] and v['passes_without_release_15ticks'] for v in result),'terminal_failed_conditions':dict(Counter(k for v in result if not v['won'] for k in v['final_failed'])),'cases':result}
out['by_task']={}
for task in ['L1','L2','CW','CCW','S1','S2','S4']:
 a=[v for v in result if v['task']==task]
 out['by_task'][task]={'successes':sum(v['won'] for v in a),'n':len(a),'failed_conditions':dict(Counter(k for v in a if not v['won'] for k in v['final_failed']))}
assert {(v['task'],v['seed']) for v in result}=={(v['task'],v['seed']) for v in full['cases'] if v['task']!='S0'}
(r/f'diagnostics-{step}.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='cases'}))
