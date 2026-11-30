"""Fetch original model/teacher revisions and verify teacher weight identity."""
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download

workspace = Path.home() / 'workspace/dicepilot_b'
cache = workspace / 'base/model_cache/hub'
for repo, revision in [
    ('nvidia/GR00T-N1.7-3B', '373d34e2723d928870157d07dc216a19a624b5bb'),
    ('nvidia/Cosmos-Reason2-2B', '9ce19a195e423419c349abfc86fd07178b230561'),
]:
    snapshot_download(repo, revision=revision, cache_dir=cache, max_workers=2)
    # GR00T's processor requests the repo name offline without a revision.
    reference = cache / ('models--' + repo.replace('/', '--')) / 'refs/main'
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(revision)
for repo, revision, folder, filename, expected in [
    ('openai/clip-vit-base-patch16', '57c216476eefef5ab752ec549e440a49ae4ae5f3',
     'clip', 'pytorch_model.bin', 'ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0'),
    ('facebook/VGGT-Omega', '1041e80fc0e911235d3426b0a3d9a81075111a53',
     'omega', 'vggt_omega_1b_512.pt', 'c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934'),
]:
    target = workspace / 'code/teachers' / folder
    snapshot_download(repo, revision=revision, local_dir=target,
                      allow_patterns=[filename, 'config.json', 'preprocessor_config.json', 'LICENSE*'], max_workers=2)
    digest = hashlib.sha256()
    with (target / filename).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    assert digest.hexdigest() == expected, repo
    print('Original teacher verified:', repo, revision, flush=True)
