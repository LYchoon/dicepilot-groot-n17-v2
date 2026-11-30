#!/bin/bash
set -u
cd ~/workspace/dicepilot_rl/bc15000
exec 8>bc-retry.lock
flock -n 8 || exit 0
while ! docker inspect dice-nft-from-bc15000 >/dev/null 2>&1; do
    test ! -e PIPELINE_STOP || exit 0
    if flock -n run.lock true; then
        bash run.sh >>pipeline.log 2>&1
    fi
    sleep 60
done
