"""Recover this PPO job's simulator stalls, leaving augmentation independent."""
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parent
lock = open(root/'watchdog.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
learner = 'dicepilot-ppo-reward-v2-100'
simulator = 'dicepilot-reward-v2-sim'
logfile = root/'long_run/train.log'

def run(*args, timeout=60):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT,timeout=timeout)

def report(**fields):
    print(json.dumps(dict(time=time.time(),**fields)),flush=True)

recoveries=0
while True:
    if (root/'long_run/STOP').exists():
        report(status='stopped_by_request')
        break
    state=json.loads(run('docker','inspect',learner))[0]['State']
    started=datetime.datetime.fromisoformat(state['StartedAt'][:19]).replace(tzinfo=datetime.timezone.utc).timestamp()
    age=time.time()-max(logfile.stat().st_mtime,started)
    if state['Running'] and age < 600:
        time.sleep(45)
        continue
    if not state['Running'] and state['ExitCode']==0:
        report(status='completed')
        break
    logs=run('docker','logs','--since',state['StartedAt'],'--tail','160',learner)
    transport_error=any(term in logs for term in ('TimeoutError:','ConnectionRefusedError','ConnectionResetError','BrokenPipeError'))
    transport_error |= 'connection.py' in logs and any(term in logs for term in ('EOFError','FileNotFoundError'))
    if not state['Running'] and not transport_error:
        report(status='needs_attention',reason='non_transport_error',tail=logs[-2500:])
        break
    if recoveries>=6:
        report(status='needs_attention',reason='recovery_limit')
        break
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder=root/('recovery-'+stamp)
    folder.mkdir()
    (folder/'learner.log').write_text(logs)
    (folder/'simulator.log').write_text(run('docker','logs','--tail','120',simulator))
    processes=subprocess.run(['docker','top',simulator,'-eo','pid,ppid,stat,etime,wchan:30,args'],
                             capture_output=True,text=True,timeout=60)
    (folder/'processes.txt').write_text(processes.stdout+processes.stderr)
    report(status='recovering',stale_seconds=age,recovery=recoveries+1)
    run('docker','stop','-t','10',learner)
    run('docker','restart','-t','10',simulator)
    since=json.loads(run('docker','inspect',simulator))[0]['State']['StartedAt']
    ready=False
    for attempt in range(60):
        if (root/'long_run/STOP').exists():
            break
        output=run('docker','logs','--since',since,'--tail','40',simulator)
        if 'SIM_READY 4' in output:
            ready=True
            break
        time.sleep(5)
    if (root/'long_run/STOP').exists():
        report(status='stopped_by_request')
        break
    if not ready:
        report(status='needs_attention',reason='simulator_startup_failed')
        break
    run('docker','start',learner)
    recoveries+=1
    report(status='resumed',recovery=recoveries)
    # Give model loading and checkpoint restoration time to emit the next log.
    time.sleep(45)
