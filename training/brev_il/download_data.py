"""Download pinned data/assets from HF; leave resumable checkpoints untouched."""
import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download as download
from huggingface_hub.errors import HfHubHTTPError


def snapshot_download(*args, **kwargs):
    for attempt in range(8):
        try:
            return download(*args, max_workers=1, **kwargs)
        except HfHubHTTPError as error:
            if error.response.status_code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 7:
                raise
            delay = max(330, int(error.response.headers.get('Retry-After', '0')))
            print(f'HF rate/server limit; retaining downloads and waiting {delay}s', flush=True)
            time.sleep(delay)

workspace = Path.home() / 'workspace'
augmentation = workspace / 'dicepilot_augmentation_20261127'
snapshot_download('LY0613/dicepilot-sim-augmentation-20261127', repo_type='dataset',
                  revision='c161a0db3592b905c1d57e90cbc3f09f8ea99ffe', local_dir=augmentation)
inventory = json.loads((augmentation / 'migration_manifest.json').read_text())
for entry in inventory['files']:
    path = augmentation / entry['path']
    assert path.stat().st_size == entry['size'], path
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    assert digest.hexdigest() == entry['sha256'], path
print('Verified 2000 successful + 44 retained recovery episodes', flush=True)

for name, repo, revision in [
    ('l12', 'weiwei23/dicepilot_l12_sim_v2', 'f8afdf650d10fe486973de39664089525916f40c'),
    ('rot', 'weiwei23/dicepilot_rot_sim_v2', 'e7a20660b6a70b30839a648072b2abb296739532'),
    ('l3', 'weiwei23/dicepilot_l3_sim_v2', 'f07a498764e039845d83fd1eef99681148bc4bea'),
]:
    snapshot_download(repo, repo_type='dataset', revision=revision,
                      local_dir=workspace / 'dicepilot_b/code/data' / name)
snapshot_download('LY0613/dicepilot-runtime-assets-20261130', repo_type='dataset',
                  revision='86569eb66d44031ebfe4eb014e3dc2255b530e8a', local_dir=workspace)
snapshot_download('LY0613/dicepilot-groot-n17-v2',
                  revision='b0eabae218fa27375118eb30c18254c7e9cf1373',
                  allow_patterns=['checkpoints/bc-step45000/*', 'checkpoints/bc-step65000/*', 'experiments/*'],
                  local_dir=workspace / 'dicepilot_hf_archive')
print('Pinned HF data/assets/inference checkpoints downloaded; full last.pt is separate', flush=True)
