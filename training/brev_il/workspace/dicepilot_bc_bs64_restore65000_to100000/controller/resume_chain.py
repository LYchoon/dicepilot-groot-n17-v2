"""Continue the migrated run only after explicit local GPU/resume validation."""
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from runtime import root, worker


def score(report):
    cases = [case for case in report['cases'] if case['task'] != 'S0']
    assert len(cases) == 45
    tasks = {}
    for name in ['L1', 'L2', 'CW', 'CCW', 'S1', 'S2', 'S4']:
        group = [case for case in cases if case['task'] == name]
        tasks[name] = dict(successes=sum(case['won'] for case in group), n=len(group))
    return dict(step=report['epoch'], successes=sum(case['won'] for case in cases),
                n=len(cases), success_rate=sum(case['won'] for case in cases)/len(cases), tasks=tasks)


def write(name, value):
    temp = root / (name + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(root / name)


def check_stop():
    if (root/'STOP').exists():
        write('migration_status.json', dict(status='stopped_by_request', time=time.time()))
        raise SystemExit(0)


def evaluate(step):
    diagnostic_dir=Path.home()/'workspace/dicepilot_rl/ppo_reward_v2_20261128'
    marker=diagnostic_dir/'diagnostic_request.json'
    assert not marker.exists(), 'Another diagnostic request is active'
    trace=diagnostic_dir/f'diagnostic-{step}.jsonl'
    if trace.exists():
        trace.rename(trace.with_name(trace.name+f'.previous-{time.time_ns()}'))
    marker.write_text(json.dumps({'output':f'/rl/ppo_reward_v2_20261128/diagnostic-{step}.jsonl'}))
    subprocess.run(['docker', 'start', 'dicepilot-reward-v2-sim'], check=True)
    try:
        started = subprocess.check_output(['docker', 'inspect', '-f', '{{.State.StartedAt}}',
                                           'dicepilot-reward-v2-sim'], text=True).strip()
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            check_stop()
            logs = subprocess.check_output(['docker', 'logs', '--since', started,
                                             'dicepilot-reward-v2-sim'], stderr=subprocess.STDOUT, text=True)
            if 'SIM_READY 4' in logs:
                break
            running = subprocess.check_output(['docker', 'inspect', '-f', '{{.State.Running}}',
                                                'dicepilot-reward-v2-sim'], text=True).strip()
            assert running == 'true', 'Simulator exited during startup'
            time.sleep(5)
        else:
            raise TimeoutError('Simulator did not become ready')
        worker(['/il/evaluate.py', '--root', '/il', '--step', str(step)])
    finally:
        try:
            subprocess.run(['docker', 'stop', '-t', '20', 'dicepilot-reward-v2-sim'], check=True)
        finally:
            marker.unlink(missing_ok=True)
    subprocess.run(['python3',str(root/'summarize_validation_diagnostics.py'),str(step)],check=True)


def retain():
    budget = json.loads((root/'budget.json').read_text())
    reports = [score(json.loads(path.read_text())) for path in root.glob('validation50-epoch-*.json')]
    best = max(reports, key=lambda row: (row['success_rate'], -row['step']))
    latest = max(reports, key=lambda row: row['step'])
    weights = root/'weights'
    candidate = weights/f"candidate-{best['step']}.pt"
    if candidate.exists():
        temp = weights/'best-policy.link'
        temp.unlink(missing_ok=True)
        os.link(candidate, temp)
        temp.replace(weights/'best-policy.pt')
    assert (weights/'best-policy.pt').exists(), 'Best policy must be restored before training'
    write('selection-excluding-S0.json', dict(best=best, latest=latest, metric='seven_task_SR_excluding_S0'))
    # Existing migration/baseline artifacts are preserved. New segment exports
    # are redundant with resumable last unless selected as best.
    for path in weights.glob('candidate-*.pt'):
        step = int(path.stem.split('-')[1])
        if not budget.get('validation_enabled', True) and step % 5000 == 0:
            continue  # Save for explicitly requested lab evaluation.
        if step > 65003 and step != best['step']:
            path.unlink()
    print(json.dumps(dict(best=best, latest=latest)), flush=True)


def main():
    lock = (root/'migration_chain.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gate = json.loads((root/'migration_passed.json').read_text())
    assert gate['gpu_resume_verified'] and gate['effective_batch'] == 64
    assert gate['fixed_cases_verified']
    assert gate['source_step'] == 65000
    budget = json.loads((root/'budget.json').read_text())
    assert budget['effective_batch'] == 64 and 64 % budget['microbatch'] == 0
    assert budget['gradient_accumulation_steps'] == 64 // budget['microbatch']
    worker(['-c', "import torch,json; from pathlib import Path; c=torch.load('/il/weights/last.pt',map_location='cpu',mmap=True,weights_only=False); Path('/il/resume_step.json').write_text(json.dumps({'step':c['step']}))"])
    current = json.loads((root/'resume_step.json').read_text())['step']
    latest_report = max(root.glob('validation50-epoch-*.json'),
                        key=lambda path: json.loads(path.read_text())['epoch'])
    schedule_path = root/'validation_schedule.json'
    schedule = json.loads(schedule_path.read_text()) if schedule_path.exists() else dict(
        interval_seconds=12*3600, last_completed_at=latest_report.stat().st_mtime)
    assert schedule['interval_steps'] == 5000
    write('validation_schedule.json', schedule)
    targets = list(range((current//1000+1)*1000, budget['training_stop_step'], 1000)) + [budget['training_stop_step']]
    for target in targets:
        check_stop()
        if target > current:
            write('migration_status.json', dict(status='training', target_step=target, time=time.time(),
                  next_validation_step=(min(((current//5000)+1)*5000,budget['training_stop_step'])
                                        if budget.get('validation_enabled', True) else None)))
            started = time.monotonic()
            worker(['/il/continue.py', '--output', '/il/weights', '--microbatch', str(budget['microbatch']), '--steps', str(target)])
            elapsed = time.monotonic()-started
            write('throughput.json', dict(start_step=current, end_step=target, seconds=elapsed,
                  seconds_per_step=elapsed/(target-current), includes_load_and_checkpoint_save=True))
            current = target
        check_stop()
        due = target % schedule['interval_steps'] == 0
        if budget.get('validation_enabled', True) and (due or target == budget['training_stop_step'] or target in budget.get('extra_validation_steps', [])) and not (root/f'validation50-epoch-{target}.json').exists():
            write('migration_status.json', dict(status='validating', step=target, time=time.time()))
            evaluate(target)
            schedule['last_completed_at'] = time.time()
            schedule['last_completed_step'] = target
            write('validation_schedule.json', schedule)
        retain()
    write('migration_status.json', dict(status='completed', step=budget['training_stop_step'], time=time.time()))


if __name__ == '__main__':
    main()
