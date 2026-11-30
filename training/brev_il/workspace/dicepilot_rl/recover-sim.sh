#!/bin/bash
set -eu
cd ~/workspace/dicepilot_rl
docker stop -t 5 dice-nft-full-50
docker restart -t 5 dice-nft-production
since=$(docker inspect -f '{{.State.StartedAt}}' dice-nft-production)
for i in $(seq 1 120); do
    if docker logs --since "$since" dice-nft-production 2>&1 | grep -q SIM_READY; then docker start dice-nft-full-50; exit; fi
    sleep 3
done
exit 1
