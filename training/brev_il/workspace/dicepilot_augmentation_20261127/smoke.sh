#!/bin/bash
set -eu
export PYTHONPATH=/aug/deps:/aug:/rl/src:/rl/lab23-src/isaaclab_contrib
exec /workspace/isaaclab/_isaac_sim/python.sh -u /aug/collect_demos.py --headless --device cpu --episodes 1 --max_batches 30 --num_envs 1 --cams side,wrist --materials wood --lang mix --seed 2711001 --root /aug/smoke_l1 --mix 1:1 --log /aug/logs --tag smoke_l1 --kit_args="--/renderer/multiGpu/enabled=false --/persistent/rtx/modes/rt/enabled=true --/persistent/rtx/modes/rt2/enabled=false --/rtx/rendermode=RaytracedLighting"
