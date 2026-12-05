"""Restore original container-visible paths without overwriting last.pt."""
import hashlib
import json
import os
import shutil
from pathlib import Path

workspace = Path.home() / 'workspace'
recipe = Path(__file__).resolve().parent
root = workspace / 'dicepilot_il_120k_20261128'
(root/'weights').mkdir(parents=True, exist_ok=True)
manifest = workspace / 'dicepilot_augmentation_20261127/il_manifest_2888/episodes.json'
phase = json.loads((root/'phase.json').read_text())
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == phase['manifest_sha256']
rows = json.loads(manifest.read_text())
assert sum(row['split']=='train' for row in rows) == 2888
original = json.loads((workspace/'dicepilot_b/code/episodes.json').read_text())
assert rows[:len(original)] == original
assert len(original) == 1140 and len(rows) == 3140
shutil.copy2(manifest, root/'episodes.json')
shutil.copy2(recipe/'migration/continue_batch4.py', root/'continue.py')
shutil.copy2(recipe/'migration/budget.json', root/'budget.json')
for directory in ['dicepilot_rl/production', 'dicepilot_rl/kit6-cache',
                  'dicepilot_rl/ppo_reward_v2_20261128/run', 'dicepilot_rl/kit/model']:
    (workspace/directory).mkdir(parents=True, exist_ok=True)
model = workspace/'dicepilot_rl/kit/model'
snapshot = workspace/'dicepilot_b/base/model_cache/hub/models--nvidia--GR00T-N1.7-3B/snapshots/373d34e2723d928870157d07dc216a19a624b5bb'
container_snapshot = Path('/mnt/HDD3/LY/dicepilot_groot_20261117/model_cache/hub')/snapshot.relative_to(workspace/'dicepilot_b/base/model_cache/hub')
model_files = ['wandb_config.json', 'NOTICE', 'config.json', 'LICENSE',
               'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
               'model.safetensors.index.json', 'trainer_state.json']
# Match the source inference directory: a base processor at the root would
# override the custom DicePilot processor/ subdirectory.
for path in model.iterdir():
    if path.name not in model_files + ['processor']:
        assert path.is_symlink(), path
        path.unlink()
links = [(model/name, container_snapshot/name) for name in model_files]
links += [(model/'processor', Path('/work/train/processor')),
          (root/'model', Path('/rl/kit/model')), (root/'weights/processor', Path('/work/train/processor'))]
for target, source in links:
    if target.is_symlink():
        assert target.readlink() == source, target
    else:
        assert not target.exists(), target
        target.symlink_to(source)
archive = workspace/'dicepilot_hf_archive'
for step in [45000, 65000]:
    target = root/'weights'/f'candidate-{step}.pt'
    source = archive/f'checkpoints/bc-step{step}/policy.pt'
    assert source.is_file(), source
    if not target.exists():
        os.link(source, target)
for source in (archive/'experiments/bc120k_20261128').glob('validation50-epoch-*.json'):
    target = root/source.name
    if not target.exists():
        shutil.copy2(source, target)
print('LAYOUT_READY: original index, 2888 train episodes, batch transition 65000 -> 65001')
