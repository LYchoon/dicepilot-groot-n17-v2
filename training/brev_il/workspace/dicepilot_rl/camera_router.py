"""Batch four single-scene camera workers for the original four-policy rollout."""
import os
from contextlib import ExitStack
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np


def observations(rows):
    states, cameras, prompts = zip(*rows)
    return (np.concatenate(states),
            {key: [frame for entry in cameras for frame in entry[key]] for key in cameras[0]},
            [prompt for group in prompts for prompt in group])


def serve(front, paths):
    with ExitStack() as contexts:
        workers = [contexts.enter_context(Client(path, family="AF_UNIX")) for path in paths]
        while True:
            method, arg = front.recv()
            for i, worker in enumerate(workers):
                worker.send((method, arg[i:i+1] if method == "step" else arg))
            rows = [worker.recv() for worker in workers]
            if method == "reset":
                front.send((observations([r[0] for r in rows]),[r[1][0] for r in rows]))
            elif method == "step":
                front.send((observations([r[0] for r in rows]),
                            *(np.concatenate([r[j] for r in rows]) for j in range(1,5))))
            elif method == "close":
                front.send(all(rows))
                return


if __name__ == "__main__":
    root = Path(os.environ.get("DICE_ROUTER_ROOT","/rl"))
    address = root/"batched-camera.sock"
    address.unlink(missing_ok=True)
    paths = [str(root/f"camera-{i}"/"env.sock") for i in range(4)]
    with Listener(str(address),family="AF_UNIX") as listener:
        while True:
            with listener.accept() as front:
                try:
                    serve(front,paths)
                except (EOFError,ConnectionError):
                    pass
