#!/bin/bash
set -eu
cd ~/workspace/dicepilot_rl
exec 9>watch-sim.lock
flock -n 9 || exit 0
while sleep 45; do
  test ! -e full_head_0/ACCEPTANCE_STOP || exit 0
  test "$(docker inspect -f '{{.State.Running}}' dice-nft-full-50)" = true || exit 0
  since=$(docker inspect -f '{{.State.StartedAt}}' dice-nft-production)
  if docker logs --since "$since" --tail 200 dice-nft-full-50 2>&1 | grep -Eq '^TimeoutError: (step|reset)$'; then
    date -Is
    bash recover-sim.sh
  fi
done
