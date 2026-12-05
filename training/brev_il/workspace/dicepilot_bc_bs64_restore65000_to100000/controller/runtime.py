"""Run isolated L40S training/evaluation with the original container paths."""
import subprocess
import sys
import os
from pathlib import Path

workspace = Path.home() / 'workspace'
root = workspace / 'dicepilot_bc_bs64_restore65000_to100000'
rl = workspace / 'dicepilot_rl'
cache = '/mnt/HDD3/LY/dicepilot_groot_20261117'


def worker(arguments):
    # The unchanged simulator creates a root-owned private Unix RPC socket.
    user = '0:0' if arguments[:1] in (['/il/evaluate.py'], ['/il/evaluate_bestdiag.py'], ['/il/evaluate_seen.py']) else f'{os.getuid()}:{os.getgid()}'
    command = ['docker', 'run', '--rm', '--name', 'dicepilot-bs64-worker',
               '--gpus', 'device=0', '--shm-size=12g', '--user', user]
    for value in ['HOME=/work', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1',
                  f'HF_HUB_CACHE={cache}/model_cache/hub', 'GROOT_PATCH_MISTRAL=1',
                  'NO_ALBUMENTATIONS_UPDATE=1', 'OMP_NUM_THREADS=4']:
        command += ['-e', value]
    for source, destination in [(rl, '/rl'), (workspace/'dicepilot_b', '/work'),
                                (workspace/'dicepilot_b/base', cache+':ro'), (root, '/il'),
                                (workspace/'dicepilot_augmentation_20261127', '/augmentation:ro')]:
        command += ['-v', f'{source}:{destination}']
    return subprocess.run(command+['dicepilot-b:l40s', 'python3', '-u']+arguments, check=True)


def simulator():
    command = ['docker', 'run', '-d', '--name', 'dicepilot-reward-v2-sim',
               '--gpus', 'device=0', '--shm-size=6g', '--entrypoint', '/bin/bash', '--user', '0:0']
    for value in ['HOME=/root', 'OMNI_KIT_ALLOW_ROOT=1', 'ACCEPT_EULA=Y',
                  'NVIDIA_DRIVER_CAPABILITIES=all', 'PYTHONPATH=/rl/src',
                  'DICEPILOT_ASSET_ROOT=/rl/usd/source/sim_to_real_so101/assets/usd']:
        command += ['-e', value]
    mounts = [(rl, '/rl'), (rl/'production', '/rl/run'), (rl/'kit6-cache', '/root/.cache'),
              (rl/'lab23-src/isaaclab', '/workspace/isaaclab/source/isaaclab:ro'),
              (rl/'lab23-apps6', '/workspace/isaaclab/apps:ro'),
              (rl/'production-context.py', '/workspace/isaaclab/source/isaaclab/isaaclab/sim/simulation_context.py:ro'),
              (workspace/'dicepilot_b/code/data', '/data:ro'),
              (workspace/'dicepilot_b/code/episodes.json', '/data_index.json:ro')]
    for source, destination in mounts:
        assert source.exists(), source
        command += ['-v', f'{source}:{destination}']
    return subprocess.run(command+['nvcr.io/nvidia/isaac-lab:3.0.0-beta2',
                                   '/rl/ppo_reward_v2_20261128/sim-launch.sh'], check=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['sim-create']:
        simulator()
    else:
        worker(sys.argv[1:])
