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
        subprocess.run(['docker', 'stop', '-t', '20', 'dicepilot-reward-v2-sim'], check=True)


def retain():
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
    print(json.dumps(dict(best=best, latest=latest)), flush=True)


def main():
    lock = (root/'migration_chain.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gate = json.loads((root/'migration_passed.json').read_text())
    assert gate['gpu_resume_verified'] and gate['effective_batch'] == 4
    assert gate['fixed_cases_verified']
    assert gate['source_step'] == 65000
    budget = json.loads((root/'budget.json').read_text())
    assert budget['effective_batch'] == 4 and budget['microbatch'] == 4
    targets = [65000] + list(range(75000, budget['total_steps'], 10000)) + [budget['total_steps']]
    for target in targets:
        check_stop()
        if target > 65000 and not (root/f'validation50-epoch-{target}.json').exists():
            write('migration_status.json', dict(status='training', target_step=target, time=time.time()))
            worker(['/il/continue.py', '--output', '/il/weights', '--microbatch', '4', '--steps', str(target)])
        check_stop()
        if not (root/f'validation50-epoch-{target}.json').exists():
            write('migration_status.json', dict(status='validating', step=target, time=time.time()))
            evaluate(target)
        retain()
    write('migration_status.json', dict(status='completed', step=budget['total_steps'], time=time.time()))


if __name__ == '__main__':
    main()
