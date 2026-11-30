"""Finite, restartable IL chain; only starts after reward-v2 PPO completes normally."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

root=Path(__file__).resolve().parent
workspace=root.parent
rl=workspace/'dicepilot_rl'
reward=rl/'ppo_reward_v2_20261128'
manifest=workspace/'dicepilot_augmentation_20261127/il_manifest_2888'
budget=json.loads((root/'budget.json').read_text())
assert budget['total_steps'] in (120000,240000)
lock=(root/'chain.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def report(status, **fields):
    item=dict(time=time.time(),status=status,**fields)
    tmp=root/'status.tmp'
    tmp.write_text(json.dumps(item,indent=2))
    tmp.replace(root/'status.json')
    print(json.dumps(item),flush=True)
def check_stop():
    if (root/'STOP').exists():
        report('stopped_by_request')
        raise SystemExit(0)
def state(name):
    return json.loads(subprocess.check_output(['docker','inspect','-f','{{json .State}}',name],text=True))
cache='/mnt/HDD3/LY/dicepilot_groot_20261117'
docker=['docker','run','--rm','--name','dicepilot-il-120k-worker','--gpus','device=0','--shm-size=12g',
        '-e','HOME=/work','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1',
        '-e',f'HF_HUB_CACHE={cache}/model_cache/hub','-e','GROOT_PATCH_MISTRAL=1',
        '-e','NO_ALBUMENTATIONS_UPDATE=1','-e','OMP_NUM_THREADS=4',
        '-e','PYTHONPATH=/work/env:/work/code:/work/code/omega_src',
        '-e','LD_LIBRARY_PATH=/work/env/torchcodec:/work/env/torch/lib',
        '-v',f'{rl}:/rl','-v',f'{workspace}/dicepilot_b:/work',
        '-v',f'{workspace}/dicepilot_b/base:{cache}:ro','-v',f'{root}:/il',
        '-v',f'{workspace}/dicepilot_augmentation_20261127:/augmentation:ro',
        '-w','/work/code','dicepilot-b:runtime','python3','-u']
def run(*args, timeout=None):
    check_stop()
    subprocess.run(docker+list(args),check=True,timeout=timeout)
def evaluate(step,smoke=False):
    for attempt in range(2):
        check_stop()
        try:
            run('/il/evaluate.py','--root','/il','--step',str(step),*(['--smoke'] if smoke else []),timeout=2400)
            return
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            subprocess.run(['docker','stop','-t','5','dicepilot-il-120k-worker'],
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
            if attempt:
                raise
            report('retrying_validation_after_sim_restart',step=step)
            subprocess.run(['docker','restart','-t','5','dicepilot-reward-v2-sim'],check=True)
            since=state('dicepilot-reward-v2-sim')['StartedAt']
            for _ in range(60):
                check_stop()
                logs=subprocess.run(['docker','logs','--since',since,'dicepilot-reward-v2-sim'],
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True).stdout
                if 'SIM_READY 4' in logs:
                    break
                time.sleep(5)
            else:
                raise RuntimeError('Simulator failed to become ready')
def summarize():
    subprocess.run(['python3',str(reward/'summarize_success.py'),
                    '--input',str(root),'--reference',str(reward/'validation_cases.json'),
                    '--output',str(root/'stats')],check=True)

try:
    report('waiting_for_PPO100_and_data_audit')
    last_wait_state=None
    while True:
        check_stop()
        if (reward/'long_run/STOP').exists():
            raise RuntimeError('PPO stop requested; IL must not start automatically')
        st=state('dicepilot-ppo-reward-v2-100')
        validation=reward/'long_run/validation50-epoch-100.json'
        if not st['Running'] and st['ExitCode']==0 and validation.is_file():
            report_data=json.loads(validation.read_text())
            assert report_data['epoch']==100 and report_data['n']==50
            if (manifest/'summary.json').exists():
                try:
                    audit=json.loads((manifest/'summary.json').read_text())
                except json.JSONDecodeError:
                    report('waiting_for_data_audit_publication')
                    time.sleep(60)
                    continue
                assert audit['original_rows_unchanged'] and audit['all_new_videos_fully_decoded']
                assert audit['manifest_sha256']==hashlib.sha256((manifest/'episodes.json').read_bytes()).hexdigest()
                break
        wait_state=(st['Running'],st['ExitCode'],validation.exists(),(manifest/'summary.json').exists())
        if wait_state!=last_wait_state:
            report('waiting_for_PPO100_and_data_audit',ppo_running=st['Running'],
                   ppo_exit=st['ExitCode'],final_validation_exists=validation.exists(),
                   data_audit_exists=(manifest/'summary.json').exists())
            last_wait_state=wait_state
        if not st['Running'] and (reward/'watchdog.log').exists():
            for line in reversed((reward/'watchdog.log').read_text().splitlines()):
                try:
                    watchdog=json.loads(line)
                except ValueError:
                    continue
                if watchdog.get('status') in ('needs_attention','stopped_by_request'):
                    raise RuntimeError(f'PPO watchdog stopped: {watchdog}')
                break
        time.sleep(60)
    assert shutil.disk_usage(root).free > 90*1024**3, 'Need 90 GiB safe atomic checkpoint headroom'
    run('-c', 'import torch; c=torch.load("/rl/ppo_reward_v2_20261128/long_run/last.pt",'
        'map_location="cpu",mmap=True,weights_only=False); '
        'assert c["iteration"]==100 and not c["pending_evaluation"]; '
        'assert c["reward_version"]=="geometry_stage_v2"; print("PPO100_COMPLETION_VERIFIED")')
    if not (root/'episodes.json').exists():
        shutil.copyfile(manifest/'episodes.json',root/'episodes.json')
    assert (root/'episodes.json').read_bytes()==(manifest/'episodes.json').read_bytes()
    if not (root/'phase.json').exists():
        phase=dict(name='success_2888',manifest='/il/episodes.json',start_step=15000,
                   manifest_sha256=hashlib.sha256((root/'episodes.json').read_bytes()).hexdigest(),
                   recovery_ratio=0.0,train_episodes=2888)
        tmp=root/'phase.tmp'
        tmp.write_text(json.dumps(phase,indent=2))
        tmp.replace(root/'phase.json')
    report('preparing_original_BC15000')
    # Different Docker bind mounts reject hard links even on one host filesystem.
    code=('from pathlib import Path; import os; '
          f'r=Path("/ws/{root.name}/weights"); r.mkdir(exist_ok=True); '
          's=Path("/ws/dicepilot_rl/bc15000/weights"); '
          '[(os.link(s/n,r/n) if not (r/n).exists() else None) '
          'for n in ("last.pt","candidate-15000.pt")]')
    subprocess.run(['docker','run','--rm','-v',f'{workspace}:/ws',
                    'dicepilot-b:runtime','python3','-c',code],check=True)
    run('/il/prepare.py')
    if not (root/'smoke.json').exists():
        run('/il/smoke.py')
    # Re-evaluate BC15000 in the same current simulator, keeping the historical 24% separate.
    if not (root/'validation50-epoch-15000.json').exists():
        report('validating_BC15000_baseline')
        evaluate(15000)
    if not (root/'selection.json').exists():
        run('/il/retain.py')
    summarize()
    if not (root/'mini_audit.json').exists():
        report('mini_training_and_resume')
        for step in (15005,15006):
            if not (root/'weights'/f'candidate-{step}.pt').exists():
                run('/il/continue.py','--output','/il/weights','--microbatch','8','--steps',str(step))
        if not (root/'mini_eval/validation50-epoch-15006.json').exists():
            evaluate(15006,smoke=True)
        run('/il/mini_audit.py')
    report('awaiting_independent_mini_review')
    while not (root/'mini_review_passed').exists():
        check_stop()
        time.sleep(60)
    targets=list(range(25000,budget['total_steps'],10000))+[budget['total_steps']]
    for step in targets:
        check_stop()
        if (root/f'done-{step}').exists():
            continue
        if not (root/'weights'/f'candidate-{step}.pt').exists():
            report('training',target_step=step)
            run('/il/continue.py','--output','/il/weights','--microbatch','8','--steps',str(step))
        if not (root/f'validation50-epoch-{step}.json').exists():
            report('validating',step=step)
            evaluate(step)
        run('/il/retain.py')
        summarize()
        if step==25000:
            run('/il/retain.py','phase1-25000')
        phase=json.loads((root/'phase.json').read_text())
        recovery_summary=workspace/'dicepilot_augmentation_20261127/recovery/il_manifest_3488/summary.json'
        if phase['name']=='success_2888' and recovery_summary.exists() and step<budget['total_steps']:
            recovery_audit=json.loads(recovery_summary.read_text())
            if recovery_audit.get('all_passed') and recovery_audit.get('recovery_count')==600:
                report('checking_recovery_phase',step=step)
                run('/il/activate_recovery.py','--step',str(step))
            else:
                report('continuing_success_data_recovery_not_ready',step=step)
        (root/f'done-{step}').touch()
    report('completed',step=budget['total_steps'])
except Exception:
    report('needs_attention',error=traceback.format_exc())
    raise
