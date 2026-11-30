"""Audit, seven-task statistics, and boundary-safe human supervision export."""
from pathlib import Path
from collections import Counter,defaultdict
import json
from recording import read_jsonl
from controller import TASKS


def load(root):
    root=Path(root);data={};errors=[]
    for name in ('frames','samples','events'):
        data[name],bad=read_jsonl(root/f'{name}.jsonl');errors.extend(bad)
    return data,errors


def check(root):
    root=Path(root);data,errors=load(root);frame_ids=set();previous=None
    for row in data['frames']:
        if row['index'] in frame_ids:errors.append({'error':'duplicate_frame','frame':row['index']})
        frame_ids.add(row['index'])
        if previous is not None and row['time_ns']<=previous:errors.append({'error':'frame_time_order'})
        previous=row['time_ns']
        for cam in ('side','wrist'):
            p=root/row['images'][cam]
            if not p.exists() or p.stat().st_size<8:errors.append({'error':'missing_image','path':str(p)})
            else:
                try:
                    from PIL import Image
                    with Image.open(p) as image:
                        if image.format!='PNG':raise ValueError('Expected PNG')
                        image.verify()
                    with Image.open(p) as image:image.load()
                except Exception as e:errors.append({'error':'unreadable_image','path':str(p),'detail':str(e)})
    for row in data['samples']:
        if row['frame_id'] not in frame_ids:errors.append({'error':'missing_frame_reference','frame':row['frame_id']})
        if row['source'] not in ('policy','human','transition','scripted'):errors.append({'error':'source'})
    starts={x['episode_id'] for x in data['events'] if x['event']=='episode_start'}
    ends={x['episode_id'] for x in data['events'] if x['event']=='episode_end'}
    total=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    seconds=(data['frames'][-1]['time_ns']-data['frames'][0]['time_ns'])/1e9 if len(data['frames'])>1 else 0
    return dict(passed=not errors,errors=errors,unclean_shutdown=not(root/'closed.json').exists(),interrupted_episodes=sorted(starts-ends),frame_count=len(frame_ids),recorded_seconds=seconds,bytes=total,estimated_2h_bytes=int(total*7200/seconds) if seconds else None,dropped_frames=sum(x.get('dropped',0) for x in data['frames']))


def statistics(root):
    data,errors=load(root);groups={};episodes={}
    for e in data['events']:
        eid=e.get('episode_id')
        if e['event']=='episode_start':episodes[eid]=dict(start=e,takeover=False,outcome='interrupted',returned=False,human_ns=0)
        if eid not in episodes:continue
        ep=episodes[eid]
        if e['event']=='takeover':ep['takeover']=True;ep['reason']=e.get('reason','unspecified')
        if e['event']=='task_complete':ep['outcome']=e['outcome']
        if e['event']=='task_cancelled':ep['outcome']=e['outcome']
        if e['event']=='fault' and ep['outcome']=='interrupted':ep['outcome']='fault'
        if e['event']=='episode_end':ep['returned']=e['returned_to_standby']
    durations=Counter();last=None;unobserved=0
    for row in data['samples']:
        if last:
            delta=max(0,row['time_ns']-last['time_ns']);ns=min(delta,100000000);unobserved+=delta-ns
            key='idle' if last['episode_id'] is None else last['source'];durations[key]+=ns
            if last['episode_id'] in episodes and key=='human':episodes[last['episode_id']]['human_ns']+=ns
        last=row
    commissioning_count=0
    for ep in episodes.values():
        start=ep['start'];task=start['task']
        if start.get('commissioning',False):
            commissioning_count+=1
            continue
        if task not in TASKS:continue
        key=(start['checkpoint']['sha256'],task)
        if key not in groups:groups[key]=dict(checkpoint=key[0],task=task,trials=0,valid_trials=0,autonomous_successes=0,takeovers=0,recovery_successes=0,outcomes=Counter(),takeover_reasons=Counter(),returned=0,human_seconds=0)
        g=groups[key];g['trials']+=1;g['valid_trials']+=ep['outcome']!='invalid';g['takeovers']+=ep['takeover'];g['returned']+=ep['returned']
        g['autonomous_successes']+=ep['outcome']=='autonomous_success' and not ep['takeover'];g['recovery_successes']+=ep['outcome']=='human_success' and ep['takeover']
        g['outcomes'][ep['outcome']]+=1;g['human_seconds']+=ep['human_ns']/1e9
        if ep['takeover']:g['takeover_reasons'][ep['reason']]+=1
    for g in groups.values():
        g['autonomous_sr']=g['autonomous_successes']/g['valid_trials'] if g['valid_trials'] else None
        g['human_recovery_sr']=g['recovery_successes']/g['takeovers'] if g['takeovers'] else None
    return dict(judgement='human_reported_not_vision_verified',groups=list(groups.values()),commissioning_episodes_excluded=commissioning_count,durations_seconds={k:v/1e9 for k,v in durations.items()},unobserved_seconds=unobserved/1e9,total_recording_seconds=(data['frames'][-1]['time_ns']-data['frames'][0]['time_ns'])/1e9 if len(data['frames'])>1 else 0,errors=errors)


def export(root,output,chunk=16):
    root=Path(root);data,errors=load(root)
    if errors:raise ValueError('Invalid journal: inspect before export')
    audit=check(root)
    if not audit['passed']:raise ValueError('Integrity audit failed')
    frames={r['index']:r for r in data['frames']};starts={};success=set()
    for e in data['events']:
        if e['event']=='episode_start':starts[e['episode_id']]=e
        if e['event']=='task_complete' and e['outcome']=='human_success':success.add(e['episode_id'])
        if e['event']=='task_cancelled':success.discard(e['episode_id'])
    success.difference_update(audit['interrupted_episodes'])
    samples=data['samples'];rows=[]
    episode_frames={}
    for eid,start in starts.items():
        next_ends=[e['time_ns'] for e in data['events'] if e.get('episode_id')==eid and e['event']=='episode_end']
        end=min(next_ends) if next_ends else float('inf')
        first=start.get('initial_frame_index')
        episode_frames[eid]=[i for i,f in frames.items() if (i>=first if first is not None else start['time_ns']<=f['time_ns']) and f['time_ns']<end]
    for i,s in enumerate(samples):
        eid=s['episode_id']
        if eid not in success or s['source']!='human' or s['dispatched'] is None:continue
        t=s['frame_id'];available=episode_frames[eid]
        if not available:continue
        initial=min(available);hist=[initial,max(initial,t-16),max(initial,t-8),t]
        if any(h not in frames or h not in available for h in hist):continue
        actions=[];mask=[]
        for j in range(chunk):
            r=samples[i+j] if i+j<len(samples) else None
            valid=r is not None and r['episode_id']==eid and r['source']=='human' and r['dispatched'] is not None and (j==0 or r['frame_id']==s['frame_id']+j)
            if mask and not mask[-1]:valid=False
            actions.append(r['dispatched'] if valid else [0.]*6);mask.append(valid)
        future=[];future_mask=[]
        for h in (8,16):
            f=t+h
            between=samples[i:i+h+1]
            valid=f in frames and f in available and len(between)==h+1 and all(r['frame_id']==t+j and r['episode_id']==eid and r['source']=='human' and r['dispatched'] is not None for j,r in enumerate(between))
            future.append(f if valid else None);future_mask.append(valid)
        rows.append(dict(episode_id=eid,frame_index=t,history=hist,history_valid=[True,t-initial>=16,t-initial>=8,True],state=s['follower'],actions=actions,action_mask=mask,future=future,future_mask=future_mask,prompt=starts[eid]['prompt'],task=starts[eid]['task'],checkpoint=starts[eid]['checkpoint'],source='human',raw_session=str(root.resolve())))
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    return dict(expert_windows=len(rows),path=str(out),format='dicepilot-real-windows-v1',note='Native GR00T window bridge; not automatically mixed with simulation data')
