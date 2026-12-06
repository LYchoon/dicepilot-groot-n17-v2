"""One explicitly requested, resumable lab comparison; no training or future queue."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path

TASKS = ['L1', 'L2', 'CW', 'CCW', 'S1', 'S2', 'S4']


def label(row):
    task = row['task']
    if row['source'] == 'rot':
        return 'CW' if task['turn_deg'] < 0 else 'CCW'
    return f"L{task['level']}" if task['level'] < 3 else task['scenario']


def make_cases(index):
    rng = random.Random(20261206)
    pools = {t: [r for r in index if r['split'] == 'validation' and label(r) == t] for t in TASKS}
    cases = []
    for repeat in range(50):
        for task in TASKS:
            row = rng.choice(pools[task])
            cases.append(dict(task=task, seed=1900000+len(cases), source=row['source'],
                              episode=row['episode'], layout=row['layout']))
    assert len(cases) == len({c['seed'] for c in cases}) == 350
    assert len({(c['source'], c['episode'], c['seed']) for c in cases}) == 350
    assert all(sum(c['task'] == t for c in cases) == 50 for t in TASKS)
    return cases


def interval(k, n):
    z = 1.959963984540054
    p = k/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [max(0., center-half), min(1., center+half)]


def summarize(rows):
    k = sum(bool(c['won']) for c in rows)
    return dict(successes=k, n=len(rows), success_rate=k/len(rows), ci95=interval(k, len(rows)))


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def main():
    from huggingface_hub import hf_hub_download, HfApi
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--steps', type=int, nargs='+', default=[100000,122000,123000])
    parser.add_argument('--cases', type=Path)
    args = parser.parse_args()
    root, base = args.root, args.base
    root.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (root/'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index = Path('/mnt/HDD4/LY/projects/dicepilot_history_future_20261129/sim/original_episodes.json')
    assert hashlib.sha256(index.read_bytes()).hexdigest() == '8a329bda54f50d450baf56e0722928c29f991bd0310ebc7ee371271e8e1bb5fd'
    cases = json.loads(args.cases.read_text()) if args.cases else make_cases(json.loads(index.read_text()))
    assert len(cases)==len({c['seed'] for c in cases})
    n = len(cases)
    case_text = json.dumps(cases, indent=2)
    cases_sha = hashlib.sha256(case_text.encode()).hexdigest()
    if (root/'cases.json').exists():
        assert (root/'cases.json').read_text() == case_text
    else:
        (root/'cases.json').write_text(case_text)
    steps = args.steps
    write(root/'protocol.json', dict(steps=steps, n_per_task={t:sum(c['task']==t for c in cases) for t in TASKS}, n_per_checkpoint=n,
        confidence_level=.95, interval='Wilson score; overall pooled approximation for balanced strata',
        estimand='equal-weight seven-task success on the existing validation scene pools',
        sample_with_replacement=True, distinct_seed_per_trial=True, seed_start=1900000,
        identical_cases_across_checkpoints=True, cases_sha256=cases_sha,
        flow_steps=4, execute_steps=8, gpu=args.gpu, revision=args.revision,
        unique_scenes={t: len({(c['source'],c['episode']) for c in cases if c['task']==t}) for t in TASKS}))
    for step in steps:
        r = root/f'step-{step}'
        for name in ['code','weights','results','sim']:
            (r/name).mkdir(parents=True, exist_ok=True)
        output = r/'results'/f'validation{n}-epoch-{step}.json'
        sim = None
        try:
            if not output.exists():
                write(root/'status.json', dict(state='preparing',step=step,time=time.time()))
                for name in ['simulator.py','rewards.py','evaluate.py']:
                    shutil.copy2(base/'code'/name,r/'code'/name)
                (r/'cases.json').write_text(case_text)
                source = (base/'code/validation50.py').read_text()
                old = f'cases = schedule(json.loads(Path("{index}").read_text()))'
                assert source.count(old)==1
                source = source.replace(old, "cases = json.loads((folder.parent/'cases.json').read_text())")
                source = source.replace('    results = []', '''    progress = folder/f'progress-{epoch}.json'
    results = json.loads(progress.read_text()) if progress.exists() else []
    assert len(results) % 4 == 0 or len(results) == len(cases)
    keys = ['task','seed','source','episode','layout']
    assert [{k:c[k] for k in keys} for c in results] == cases[:len(results)]''')
                source = source.replace('range(0,len(cases),4)', 'range(len(results),len(cases),4)')
                source = source.replace('        print(json.dumps(dict(validation_epoch=', '''        tmp_progress=progress.with_suffix('.tmp')
        tmp_progress.write_text(json.dumps(results))
        tmp_progress.replace(progress)
        print(json.dumps(dict(validation_epoch=''', 1)
                source = source.replace('total=50', 'total=len(cases)').replace('validation50-epoch-', f'validation{n}-epoch-')
                compile(source, 'validation50.py', 'exec')
                (r/'code/validation50.py').write_text(source)
                for name in ['exec_sim.sh','launch_sim.sh','evaluate.sh']:
                    text=(base/name).read_text().replace(str(base),str(r)).replace('--step 122000',f'--step {step}')
                    text=text.replace('CUDA_VISIBLE_DEVICES=0',f'CUDA_VISIBLE_DEVICES={args.gpu}')
                    text=text.replace('/renderer/activeGpu=0',f'/renderer/activeGpu={args.gpu}')
                    for cache in ['home','kit-cache','kit-logs','kit-data','tmp-runtime','cache-kit']:
                        dest=r/'isolated-sim'/cache
                        dest.mkdir(parents=True,exist_ok=True)
                        text=text.replace('$S/'+cache,str(dest))
                    (r/name).write_text(text)
                diagnostic_summary=(base/'code/summarize.py').read_text().replace(str(base),str(r))
                diagnostic_summary=diagnostic_summary.replace('diagnostic-122000.jsonl',f'diagnostic-{step}.jsonl')
                diagnostic_summary=diagnostic_summary.replace('validation50-epoch-',f'validation{n}-epoch-')
                diagnostic_summary=diagnostic_summary.replace('len(result)==45',f'len(result)=={n}').replace("'n':45", f"'n':{n}")
                (r/'code/summarize.py').write_text(diagnostic_summary)
                if not (r/'model').exists():
                    (r/'model').symlink_to(base/'model', target_is_directory=True)
                write(r/'diagnostic_request.json', {'output':f'/test/diagnostic-{step}.jsonl'})
                repo_path=f'checkpoints/bc-step{step}/policy.pt'
                weight=r/'weights'/f'candidate-{step}.pt'
                if not weight.exists():
                    cached=Path(hf_hub_download('LY0613/dicepilot-groot-n17-v2',repo_path,
                        revision=args.revision,local_dir=root/'hf'))
                    os.link(cached,weight)
                metadata=HfApi().get_paths_info('LY0613/dicepilot-groot-n17-v2',[repo_path],revision=args.revision)[0]
                digest=hashlib.sha256()
                with weight.open('rb') as stream:
                    for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
                assert weight.stat().st_size==metadata.size and digest.hexdigest()==metadata.lfs.sha256
                write(r/'weight_verified.json',dict(step=step,sha256=digest.hexdigest(),revision=args.revision))
                write(root/'status.json',dict(state=f'waiting_for_gpu{args.gpu}',step=step,time=time.time()))
                while int(subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())>1000:
                    time.sleep(30)
                (r/'sim/env.sock').unlink(missing_ok=True)
                with (r/'sim.log').open('w') as log:
                    sim=subprocess.Popen(['bash',str(r/'launch_sim.sh')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+900
                while 'SIM_READY 4' not in (r/'sim.log').read_text(errors='replace'):
                    if sim.poll() is not None:raise RuntimeError('Simulator exited')
                    if time.monotonic()>deadline:raise TimeoutError('Simulator startup')
                    time.sleep(5)
                write(root/'status.json',dict(state='evaluating',step=step,n=n,time=time.time()))
                with (r/'evaluation.log').open('a') as log:
                    subprocess.run(['bash',str(r/'evaluate.sh')],stdout=log,stderr=subprocess.STDOUT,check=True)
                subprocess.run(['python3',str(r/'code/summarize.py'),str(step)],check=True,stdout=subprocess.DEVNULL)
            report=json.loads(output.read_text());rows=report['cases']
            assert len(rows)==n and [{k:c[k] for k in cases[0]} for c in rows]==cases
            summary=dict(step=step,overall=summarize(rows),by_task={t:summarize([c for c in rows if c['task']==t]) for t in TASKS},cases_sha256=cases_sha,confidence_level=.95)
            write(r/'summary-ci95.json',summary)
            comparisons=[json.loads(p.read_text()) for p in root.glob('step-*/summary-ci95.json')]
            write(root/'comparison.json',sorted(comparisons,key=lambda x:x['step']))
            print(json.dumps(summary),flush=True)
        except Exception as error:
            write(root/'status.json',dict(state='failed',step=step,error=str(error),time=time.time()))
            raise
        finally:
            if sim is not None and sim.poll() is None:
                os.killpg(sim.pid,signal.SIGTERM)
                try:sim.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(sim.pid,signal.SIGKILL);sim.wait()
    write(root/'status.json',dict(state='complete',steps=steps,time=time.time()))


if __name__ == '__main__':
    main()
