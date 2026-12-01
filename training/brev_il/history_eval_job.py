"""Download a lab checkpoint, borrow the GPU at a saved boundary, resume BC."""
import fcntl
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from runtime import root, workspace

recipe = Path(__file__).resolve().parent
history = workspace/'dicepilot_history_eval_20000'
history.mkdir(exist_ok=True)
job_lock = (history/'job.lock').open('w')
fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def status(state, **values):
    report = dict(state=state, time=time.time(), **values)
    temp = history/'status.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(history/'status.json')
    print(json.dumps(report), flush=True)


status('downloading')
checkpoint = Path(hf_hub_download('LY0613/dicepilot-groot-n17-v2',
    'history_future/step20000/policy.pt', revision='eb2072fc4c4a1756afc3adacf24f6dcc5d2366d4', local_dir=history/'weights'))
snapshot_download('LY0613/dicepilot-runtime-assets-20261130', repo_type='dataset',
    revision='5a5b25358c121daace9ce85e093722745bbba2bf', allow_patterns=['history_eval_20000/*'],
    local_dir=history/'inputs', max_workers=1)
receipt = json.loads((history/'inputs/history_eval_20000/weight_receipt.json').read_text())
digest = hashlib.sha256()
with checkpoint.open('rb') as stream:
    for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
assert digest.hexdigest() == receipt['sha256'] and checkpoint.stat().st_size == receipt['bytes']
fixed = json.loads((history/'inputs/history_eval_20000/fixed45_cases.json').read_text())
reference = json.loads((root/'validation50-epoch-65000.json').read_text())['cases']
assert fixed == [{key:case[key] for key in fixed[0]} for case in reference if case['task']!='S0']
(history/'native').mkdir(exist_ok=True)
shutil.copy2(workspace/'dicepilot_b/code/v2_statistics.json', history/'native/v2_statistics.json')
(history/'transfer_verified.json').write_text(json.dumps(receipt,indent=2))
stop = root/'STOP';marker = 'history_eval_step20000\n'
assert not stop.exists(), 'Existing stop request takes precedence'
stop.write_text(marker)
status('waiting_for_saved_BC_boundary', checkpoint_sha256=digest.hexdigest(), step=20000)
chain_lock = (root/'migration_chain.lock').open('w')
fcntl.flock(chain_lock, fcntl.LOCK_EX)
assert json.loads((root/'migration_status.json').read_text())['status']=='stopped_by_request'
assert stop.read_text()==marker
error = None
try:
    subprocess.run(['docker','start','dicepilot-reward-v2-sim'],check=True)
    started = subprocess.check_output(['docker','inspect','-f','{{.State.StartedAt}}','dicepilot-reward-v2-sim'],text=True).strip()
    deadline = time.monotonic()+900
    while time.monotonic()<deadline:
        logs = subprocess.check_output(['docker','logs','--since',started,'dicepilot-reward-v2-sim'],stderr=subprocess.STDOUT,text=True)
        if 'SIM_READY 4' in logs:break
        assert subprocess.check_output(['docker','inspect','-f','{{.State.Running}}','dicepilot-reward-v2-sim'],text=True).strip()=='true'
        time.sleep(5)
    else:raise TimeoutError('Simulator startup')
    command = ['docker','run','--rm','--name','dicepilot-history-eval-20000','--gpus','device=0','--shm-size=12g']
    for item in ['HOME=/work','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','GROOT_PATCH_MISTRAL=1',
                 'NO_ALBUMENTATIONS_UPDATE=1','OMP_NUM_THREADS=4',
                 'HF_HUB_CACHE=/mnt/HDD3/LY/dicepilot_groot_20261117/model_cache/hub',
                 'PYTHONPATH=/history/code:/work/code:/work/code/omega_src']:
        command += ['-e',item]
    for source,dest in [(workspace/'dicepilot_b','/work'),(workspace/'dicepilot_b/base','/mnt/HDD3/LY/dicepilot_groot_20261117:ro'),
                        (workspace/'dicepilot_rl','/rl'),(history,'/history'),
                        (recipe.parent.parent/'evaluation/history_future','/history/code:ro')]:
        command += ['-v',f'{source}:{dest}']
    command += ['dicepilot-b:l40s','python3','-u','/history/code/evaluate_history.py',
                '--root','/history','--checkpoint','/history/'+str(checkpoint.relative_to(history)),
                '--output','/history/results','--step','20000','--socket','/rl/ppo_reward_v2_20261128/run/env.sock',
                '--manifest','/work/code/episodes.json','--fixed-cases','/history/inputs/history_eval_20000/fixed45_cases.json']
    for smoke in [True,False]:
        status('smoke' if smoke else 'validating_45')
        with (history/('smoke.log' if smoke else 'validation.log')).open('w') as log:
            subprocess.run(command+(['--smoke'] if smoke else []),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
    report = json.loads((history/'results/validation45-epoch-20000.json').read_text())
    assert report['n']==45 and [{key:case[key] for key in fixed[0]} for case in report['cases']]==fixed
    status('complete',step=20000,successes=report['successes'],n=45,
           tasks={task:dict(successes=sum(c['won'] for c in report['cases'] if c['task']==task),
                            n=sum(c['task']==task for c in report['cases'])) for task in ['L1','L2','CW','CCW','S1','S2','S4']})
except Exception as caught:
    error = caught
    status('evaluation_failed',error=repr(caught))
finally:
    subprocess.run(['docker','rm','-f','dicepilot-history-eval-20000'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run(['docker','stop','-t','20','dicepilot-reward-v2-sim'],check=False)
    resume = stop.exists() and stop.read_text()==marker
    if resume:stop.unlink()
    fcntl.flock(chain_lock, fcntl.LOCK_UN)
    if resume:
        with (workspace/'bc-extension-250000.log').open('a') as log:
            process = subprocess.Popen(['python3','-u',str(recipe/'resume_chain.py')],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=recipe)
        (history/'bc_resumed.json').write_text(json.dumps(dict(pid=process.pid,time=time.time())))
    else:print('External STOP changed; BC was not restarted',flush=True)
if error:raise error
