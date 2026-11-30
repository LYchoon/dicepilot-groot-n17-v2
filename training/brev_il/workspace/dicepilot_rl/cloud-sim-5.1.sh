cd ~/workspace/dicepilot_rl
mkdir -p run
chmod 700 run
docker run --name dice-nft-cloud-sim --restart unless-stopped -d --entrypoint /workspace/isaaclab/_isaac_sim/python.sh --gpus all --shm-size=6g -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all -e PYTHONPATH=/rl/src -e DICEPILOT_ASSET_ROOT=/rl/usd/source/sim_to_real_so101/assets/usd -v "$PWD:/rl" -v "$HOME/workspace/dicepilot_b/code/data:/data:ro" -v "$HOME/workspace/dicepilot_b/code/episodes.json:/data_index.json:ro" nvcr.io/nvidia/isaac-lab:2.3.2 -u /rl/simulator.py --headless --device cpu --count 4 --kit_args=--/renderer/multiGpu/enabled=false
