"""Wait for verified downloads, test real resume, then validate fixed cases.

This runs once on a fresh step-65000 destination. Failures stop for inspection;
it never starts the long training chain or deletes an instance.
"""
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from runtime import root, workspace
from resume_chain import evaluate, retain

recipe = Path(__file__).resolve().parent
migration = root/'migration'
migration.mkdir(exist_ok=True)
last = root/'weights/last.pt'
expected = 'dd87ef5612dcaa70e6d2b45c7fb2b8f3f8fc655d0c72fd4c0827c0b526e4a613'
deadline = time.monotonic() + 4*3600
while time.monotonic() < deadline:
    downloaded = 'Pinned HF data/assets/inference checkpoints downloaded' in (workspace/'hf-download-retry.log').read_text(errors='replace')
    if downloaded and last.exists() and last.stat().st_size == 21580612569:
        digest = hashlib.sha256()
        with last.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024**2), b''):
                digest.update(block)
        if digest.hexdigest() == expected:
            break
    time.sleep(30)
else:
    raise TimeoutError('Downloads/checkpoint not complete; no training started')
assert shutil.disk_usage(root).free > 90*1024**3
subprocess.run(['python3', str(recipe/'prepare_layout.py')], check=True)
for name in ['audit_checkpoint.py']:
    shutil.copy2(recipe/'migration'/name, migration/name)
shutil.copy2(recipe/'verify_resume.py', migration/'verify_resume.py')


def run(arguments, log):
    with (migration/log).open('w') as output:
        subprocess.run(['python3', str(recipe/'runtime.py')]+arguments,
                       stdout=output, stderr=subprocess.STDOUT, check=True)


run(['/il/migration/audit_checkpoint.py', '/il/weights/last.pt', '/il/migration/checkpoint_audit.json'], 'audit.log')
os.link(last, migration/'source-step65000.pt')
run(['/il/continue.py', '--output', '/il/weights', '--microbatch', '4', '--steps', '65002'], 'smoke65002.log')
os.link(last, migration/'step65002.pt')
run(['/il/continue.py', '--output', '/il/weights', '--microbatch', '4', '--steps', '65003'], 'smoke65003.log')
run(['/il/migration/verify_resume.py'], 'verify_resume.log')
subprocess.run(['python3', str(recipe/'runtime.py'), 'sim-create'], check=True)
evaluate(65000)
report = json.loads((root/'validation50-epoch-65000.json').read_text())
reference = json.loads((root/'validation50-epoch-55000.json').read_text())
keys = ['task', 'seed', 'source', 'episode', 'layout']
assert [{key:case[key] for key in keys} for case in report['cases']] == [
    {key:case[key] for key in keys} for case in reference['cases']]
retain()
gate = json.loads((root/'migration_passed.json').read_text())
gate['fixed_cases_verified'] = True
gate['validation_step'] = 65000
(root/'migration_passed.json').write_text(json.dumps(gate, indent=2))
print('MIGRATION_SMOKE_AND_FIXED_CASE_VALIDATION_PASSED', flush=True)
