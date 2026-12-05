"""Finish the 2026-12-05 migration after downloads/build; fail closed on errors."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

w = Path.home() / 'workspace'
stage = w / 'migration_pro6000_20261205'
root = w / 'dicepilot_bc_bs64_restore65000_to100000'
recipe = Path(__file__).resolve().parent


def wait_for(predicate, label):
    deadline = time.monotonic() + 6 * 3600
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(label)
        time.sleep(30)
    print(label, flush=True)


def image_ready():
    return subprocess.run(['docker', 'image', 'inspect', 'dicepilot-b:l40s'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


wait_for(lambda: 'DOWNLOADS_COMPLETE' in (stage/'setup.log').read_text(errors='replace'), 'Downloads ready')
wait_for(image_ready, 'Training image ready')
wait_for(lambda: (stage/'checkpoint.json').exists(), 'Source checksum ready')
receipt = json.loads((stage/'checkpoint.json').read_text())
snapshot = stage/'resume.pt'
wait_for(lambda: snapshot.exists() and snapshot.stat().st_size == receipt['bytes'], 'Checkpoint size ready')
with snapshot.open('rb') as stream:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024**2), b''):
        digest.update(block)
    assert digest.hexdigest() == receipt['sha256']
assert receipt['step'] == 121000
assert shutil.disk_usage(w).free > 90 * 1024**3

records = hf_hub_download('LY0613/dicepilot-runtime-assets-20261130',
    'migration/pro6000_20261205/records.tar.gz', repo_type='dataset',
    revision='58613fdea8c5d937b4652e28ffa5d101f9225fee')
with tarfile.open(records) as archive:
    for member in archive.getmembers():
        assert member.isfile() and (w/member.name).resolve().is_relative_to(w.resolve())
    archive.extractall(w)
# HF assets may contain older code: the pinned Git checkout wins.
shutil.copytree(recipe/'workspace', w, dirs_exist_ok=True)
subprocess.run([sys.executable, str(recipe/'prepare_layout.py')], check=True)
weights = root/'weights'
weights.mkdir(exist_ok=True)
assert not (weights/'last.pt').exists()
os.link(snapshot, weights/'last.pt')
best = hf_hub_download('LY0613/dicepilot-groot-n17-v2',
    'checkpoints/bc-step100000/policy.pt', revision='9724095cfce6c7e8751703a6e9af95ac66b034a4')
shutil.copyfile(best, weights/'best-policy.pt')
os.link(weights/'best-policy.pt', weights/'candidate-100000.pt')
for target, source in [(root/'model', '/rl/kit/model'), (weights/'processor', '/work/train/processor')]:
    if not target.is_symlink():
        assert not target.exists()
        target.symlink_to(source)
assert not (root/'STOP').exists()
sys.path.insert(0, str(root/'controller'))
from runtime import worker, simulator

for step in [121002, 121003]:
    with (stage/f'smoke-{step}.log').open('w') as output:
        subprocess.run([sys.executable, str(root/'controller/runtime.py'),
            '/il/continue.py', '--output', '/il/weights', '--microbatch', '4', '--steps', str(step)],
            stdout=output, stderr=subprocess.STDOUT, check=True)
    if step == 121002:
        os.link(weights/'last.pt', stage/'step121002.pt')

shutil.copyfile(recipe/'verify_pro6000.py', root/'verify_pro6000.py')
os.link(snapshot, root/'source121000.pt')
os.link(stage/'step121002.pt', root/'smoke121002.pt')
worker(['/il/verify_pro6000.py'])
wait_for(lambda: subprocess.run(['docker', 'image', 'inspect', 'nvcr.io/nvidia/isaac-lab:3.0.0-beta2'],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0, 'Simulator image ready')
simulator()
try:
    wait_for(lambda: 'SIM_READY 4' in subprocess.check_output(
        ['docker','logs','dicepilot-reward-v2-sim'], stderr=subprocess.STDOUT, text=True), 'Simulator ready')
finally:
    subprocess.run(['docker','stop','-t','20','dicepilot-reward-v2-sim'], check=True)
gate = json.loads((root/'migration_passed.json').read_text())
assert gate['pro6000_resume_verified'] and gate['tested_step'] == 121003
gate['simulator_startup_verified'] = True
(root/'migration_passed.json').write_text(json.dumps(gate, indent=2))
with (root/'pro6000-chain.log').open('a') as log:
    process = subprocess.Popen(['python3','-u',str(root/'controller/resume_chain.py')],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
(stage/'started.json').write_text(json.dumps(dict(pid=process.pid, source_step=121000,
    tested_step=121003, target_step=150000, effective_batch=64), indent=2))
print('PRO6000_TRAINING_STARTED', process.pid, flush=True)
