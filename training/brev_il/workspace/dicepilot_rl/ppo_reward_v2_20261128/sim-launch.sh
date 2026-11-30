#!/bin/bash
export PYTHONPATH=/rl/lab23-src/isaaclab_contrib:$PYTHONPATH
exec /workspace/isaaclab/_isaac_sim/python.sh -u /rl/ppo_reward_v2_20261128/simulator.py --headless --device cpu --count 4 --kit_args="--/renderer/multiGpu/enabled=false --/persistent/rtx/modes/rt/enabled=true --/persistent/rtx/modes/rt2/enabled=false --/rtx/rendermode=RaytracedLighting"
