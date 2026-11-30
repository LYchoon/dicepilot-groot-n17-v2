#!/bin/bash
set -eu
export PYTHONPATH=/aug/deps:/aug:/rl/src:/rl/lab23-src/isaaclab_contrib
exec /workspace/isaaclab/_isaac_sim/python.sh -u /aug/campaign.py
