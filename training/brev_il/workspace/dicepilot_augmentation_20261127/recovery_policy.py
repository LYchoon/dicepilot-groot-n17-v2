"""Frozen BC15000 inference service for recovery demonstration collection."""
import json
import os
from multiprocessing.connection import Listener
from pathlib import Path

import torch
from infer_export import load_policy, predict

root = Path("/aug/recovery")
root.mkdir(exist_ok=True)
socket = root / "policy.sock"
socket.unlink(missing_ok=True)
policy = load_policy("bc", "/rl/kit/model", "/rl/bc15000/hf-export")
torch.manual_seed(2711600)
print(json.dumps({"ready": True, "checkpoint": "bc-15000.safetensors",
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated()}), flush=True)
with Listener(str(socket), family="AF_UNIX", authkey=b"dicepilot-recovery-local") as server:
    os.chmod(socket, 0o600)
    while True:
        with server.accept() as connection:
            while True:
                try:
                    message = connection.recv()
                except EOFError:
                    break
                if message["method"] == "seed":
                    torch.manual_seed(message["seed"])
                    connection.send(True)
                else:
                    output = predict(policy, message["side"], message["wrist"],
                                     message["state"], message["task"])
                    connection.send(output)

