"""Read completed fixed-case evaluations without touching training or selection."""
import argparse
import csv
import fcntl
import io
import json
from pathlib import Path
import time

TASKS=('L1','L2','CW','CCW','S0','S1','S2','S4')
IDENTITY=('task','seed','source','episode','layout')
NOTE='每個task的最高分可能來自不同checkpoint，不能組合成單一模型的整體成功率。統計不修改選模或權重。'

def read_results(folder,reference,baseline=None):
    paths=list(folder.glob('validation50-epoch-*.json'))
    if baseline is not None:
        paths.append(baseline)
    epochs={}
    for path in paths:
        data=json.loads(path.read_text())
        cases=data['cases']
        identity=[{key:case[key] for key in IDENTITY} for case in cases]
        if identity!=reference:
            raise ValueError(f'Fixed validation cases differ in {path}')
        if len(cases)!=50 or data['n']!=50 or not all(type(c['won']) is bool for c in cases):
            raise ValueError(f'Incomplete or invalid results in {path}')
        if sum(c['won'] for c in cases)!=data['successes']:
            raise ValueError(f'Success count mismatch in {path}')
        metrics={}
        for task in TASKS:
            selected=[c for c in cases if c['task']==task]
            if not selected:
                raise ValueError(f'Missing task {task} in {path}')
            successes=sum(c['won'] for c in selected)
            metrics[task]=dict(successes=successes,n=len(selected),sr=successes/len(selected))
        for name,selected in [('overall',cases),('exclude_S0',[c for c in cases if c['task']!='S0'])]:
            successes=sum(c['won'] for c in selected)
            metrics[name]=dict(successes=successes,n=len(selected),sr=successes/len(selected))
        for name,tasks in [('macro',TASKS),('macro_exclude_S0',[t for t in TASKS if t!='S0'])]:
            metrics[name]=dict(successes=None,n=None,sr=sum(metrics[t]['sr'] for t in tasks)/len(tasks),task_count=len(tasks))
        row=dict(epoch=data['epoch'],source=str(path),metrics=metrics)
        if data['epoch'] in epochs and epochs[data['epoch']]['metrics']!=metrics:
            raise ValueError(f'Conflicting epoch {data["epoch"]}')
        epochs[data['epoch']]=row
    return [epochs[e] for e in sorted(epochs)]

def outputs(rows):
    latest=rows[-1]
    peaks={}
    for name in latest['metrics']:
        best=max(rows,key=lambda row:row['metrics'][name]['sr'])
        peaks[name]=dict(latest=latest['metrics'][name],best_sr=best['metrics'][name]['sr'],
                         best_epoch=best['epoch'],best_successes=best['metrics'][name]['successes'],best_n=best['metrics'][name]['n'])
    summary=dict(latest_epoch=latest['epoch'],completed_epochs=[r['epoch'] for r in rows],
                 fixed_cases_verified=True,metrics=peaks,note=NOTE)
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=['epoch','task','successes','n','sr'])
    writer.writeheader()
    for row in rows:
        for task,metric in row['metrics'].items():
            writer.writerow(dict(epoch=row['epoch'],task=task,**{k:metric[k] for k in ['successes','n','sr']}))
    markdown=[f'# 驗證成功率統計',f'\n最新完成 epoch {latest["epoch"]}。所有結果使用相同50題。',
              '\n| Task／指標 | 最新成功數 | 最新SR | 目前最高SR | 最佳epoch |',
              '|---|---:|---:|---:|---:|']
    for task,metric in peaks.items():
        value=metric['latest']
        count=f'{value["successes"]}/{value["n"]}' if value['n'] is not None else '各task等權平均'
        markdown.append(f'| {task} | {count} | {value["sr"]:.2%} | {metric["best_sr"]:.2%} | {metric["best_epoch"]} |')
    markdown+=['',NOTE,'','overall為50題micro平均，macro為8類task等權平均。exclude_S0為排除S0後的micro平均，macro_exclude_S0為其餘7類task等權平均。']
    return {'per_task_success_rates.csv':stream.getvalue(),
            'per_task_success_rates.json':json.dumps(rows,ensure_ascii=False,indent=2),
            'summary.json':json.dumps(summary,ensure_ascii=False,indent=2),
            'summary.md':'\n'.join(markdown)+'\n'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    reference=json.loads(args.reference.read_text())
    assert len(reference)==50
    args.output.mkdir(parents=True,exist_ok=True)
    lock=open(args.output/'summarizer.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=None
    while True:
        try:
            rows=read_results(args.input,reference,args.baseline)
            if rows:
                content=outputs(rows)
                if content['per_task_success_rates.json']!=previous:
                    for name,text in content.items():
                        target=args.output/name
                        temp=target.with_suffix(target.suffix+'.tmp')
                        temp.write_text(text,encoding='utf-8')
                        temp.replace(target)
                    previous=content['per_task_success_rates.json']
                    print(json.dumps(dict(latest_epoch=rows[-1]['epoch'],epochs=len(rows),output=str(args.output))),flush=True)
                if rows[-1]['epoch']>=100:
                    return
        except (ValueError,KeyError,OSError) as error:
            # Do not publish an inconsistent table; keep the last verified snapshot.
            if not args.watch:
                raise
            print(json.dumps(dict(error=str(error),time=time.time())),flush=True)
        if not args.watch:
            return
        time.sleep(60)

if __name__=='__main__':
    main()
