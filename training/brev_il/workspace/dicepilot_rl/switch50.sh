set -eu
cd ~/workspace/dicepilot_rl
docker wait dice-nft-full-0
cd full_head_0
cp --reflink=auto best.pt best-before-50.pt
mv train50.next train_nft.py
mv ACCEPTANCE_STOP stopped-before-50
cd ..
cp production-sim.py production-pre50.py
mv production50.next production-sim.py
docker restart dice-nft-production
for i in $(seq 1 150); do
    if docker logs --since "$(docker inspect -f '{{.State.StartedAt}}' dice-nft-production)" dice-nft-production 2>&1 | grep -q SIM_READY; then
        bash full_head_0/start50.sh
        exit
    fi
    sleep 4
done
exit 1
