"""Finish the current 122k job and split the requested 123k evaluation over two GPUs."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from run import TASKS, summarize, write

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--base',type=Path,required=True)
p.add_argument('--revision',required=True)
p.add_argument('--queue-pid',type=int,required=True)
p.add_argument('--evaluation-pid',type=int,required=True)
p.add_argument('--sim-pid',type=int,required=True)
args=p.parse_args();root=args.root
assert json.loads((root/'status.json').read_text())['step']==122000
def cmd(pid):
    f=Path(f'/proc/{pid}/cmdline')
    return f.read_bytes().replace(b'\0',b' ').decode() if f.exists() else ''
assert str(root/'run.py') in cmd(args.queue_pid)
assert str(root/'step-122000/code/evaluate.py') in cmd(args.evaluation_pid)
assert '/test/code/simulator.py' in cmd(args.sim_pid)
sim_group=os.getpgid(args.sim_pid)
sim_identity=Path(f'/proc/{args.sim_pid}/stat').read_text().split()[21]
cases=json.loads((root/'cases.json').read_text())
assert len(cases)==350 and len({c['seed'] for c in cases})==350
parts={1:cases[:208],0:cases[208:]}
assert parts[1]+parts[0]==cases
for gpu,part in parts.items():write(root/f'gpu{gpu}-cases.json',part)
# Terminate only the scheduler; the current evaluator and its simulator continue.
os.kill(args.queue_pid,signal.SIGTERM)
write(root/'parallel_plan.json',dict(step=123000,gpu1_cases=208,gpu0_cases=142,
    gpu0_first_finishes=122000,original_batch_boundaries_preserved=True))
processes={}
def launch(gpu):
    folder=root/f'gpu{gpu}';folder.mkdir(exist_ok=True)
    with (folder/'queue.log').open('a') as log:
        processes[gpu]=subprocess.Popen([
            '/mnt/HDD3/LY/dicepilot_groot_20261117/.venv/bin/python','-u',str(root/'run.py'),
            '--root',str(folder),'--base',str(args.base),'--revision',args.revision,
            '--gpu',str(gpu),'--steps','123000','--cases',str(root/f'gpu{gpu}-cases.json')],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
launch(1)
try:
    write(root/'status.json',dict(state='parallel_evaluation',gpu0_step=122000,gpu1_step=123000,time=time.time()))
    r=root/'step-122000';output=r/'results/validation350-epoch-122000.json'
    while not output.exists():
        if str(r/'code/evaluate.py') not in cmd(args.evaluation_pid) and not output.exists():
            raise RuntimeError('Original 122k evaluator exited without a final result')
        time.sleep(10)
    rows=json.loads(output.read_text())['cases']
    assert [{k:c[k] for k in cases[0]} for c in rows]==cases
    subprocess.run(['python3',str(r/'code/summarize.py'),'122000'],check=True,stdout=subprocess.DEVNULL)
    sha=hashlib.sha256((root/'cases.json').read_bytes()).hexdigest()
    write(r/'summary-ci95.json',dict(step=122000,overall=summarize(rows),by_task={t:summarize([c for c in rows if c['task']==t]) for t in TASKS},cases_sha256=sha,confidence_level=.95))
    identity=Path(f'/proc/{args.sim_pid}/stat')
    if identity.exists() and identity.read_text().split()[21]==sim_identity:
        os.killpg(sim_group,signal.SIGTERM)
    launch(0)
    write(root/'status.json',dict(state='parallel_evaluation',step=123000,gpu0_cases=142,gpu1_cases=208,time=time.time()))
    for gpu,process in processes.items():
        if process.wait()!=0:raise RuntimeError(f'GPU {gpu} shard failed; inspect its queue log')
    merged=[]
    target=root/'step-123000';(target/'results').mkdir(parents=True,exist_ok=True)
    with (target/'diagnostic-123000.jsonl').open('wb') as out:
        for gpu in [1,0]:
            folder=root/f'gpu{gpu}/step-123000'
            report=json.loads((folder/f'results/validation{len(parts[gpu])}-epoch-123000.json').read_text())
            assert [{k:c[k] for k in cases[0]} for c in report['cases']]==parts[gpu]
            merged.extend(report['cases'])
            with (folder/'diagnostic-123000.jsonl').open('rb') as stream:shutil.copyfileobj(stream,out)
    assert [{k:c[k] for k in cases[0]} for c in merged]==cases
    assert len({c['seed'] for c in merged})==350
    write(target/'results/validation350-epoch-123000.json',dict(epoch=123000,n=350,successes=sum(c['won'] for c in merged),cases=merged,parallel_gpus=[0,1]))
    write(target/'summary-ci95.json',dict(step=123000,overall=summarize(merged),by_task={t:summarize([c for c in merged if c['task']==t]) for t in TASKS},cases_sha256=sha,confidence_level=.95))
    summaries=[json.loads((root/f'step-{step}/summary-ci95.json').read_text()) for step in [100000,122000,123000]]
    write(root/'comparison.json',summaries)
    write(root/'status.json',dict(state='complete',steps=[100000,122000,123000],time=time.time()))
except Exception as error:
    write(root/'status.json',dict(state='parallel_failed',error=str(error),time=time.time()))
    raise
