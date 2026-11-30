"""Sample aligned demonstration windows directly from the three LeRobot v3 repositories."""
from functools import lru_cache

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torchcodec.decoders import VideoDecoder

from gr00t.data.types import VLAStepData


@lru_cache(maxsize=12)
def episode_data(file, start, length):
    t = pq.read_table(file, columns=["observation.state", "action", "annotation.injected"]).slice(start, length)
    return tuple(np.array(t[key].to_pylist(), dtype=dtype) for key, dtype in
                 [("observation.state", np.float32), ("action", np.float32), ("annotation.injected", bool)])


@lru_cache(maxsize=12)
def decoder(path):
    return VideoDecoder(path, num_ffmpeg_threads=1, seek_mode="exact")


def samples(row, times, processor):
    frames = {}
    for cam, (path, offset) in row["cameras"].items():
        frames[cam] = decoder(path).get_frames_at((times + offset).tolist()).data.permute(0, 2, 3, 1).numpy()
    state, action, injected = episode_data(row["file"], row["start"], row["length"])
    results = []
    for j, t in enumerate(times):
        indices = t + np.arange(16)
        clipped = indices.clip(max=len(state) - 1)
        def joints(values):
            return {"single_arm": values[:, :5], "gripper": values[:, 5:]}
        images = {cam: [array[j] if processor.use_albumentations else Image.fromarray(array[j])] for cam, array in frames.items()}
        message = VLAStepData(images=images, states=joints(state[t:t+1]), actions=joints(action[clipped]), text=row["instruction"])
        item = processor([{"content": message}])
        mask = torch.from_numpy((indices >= len(state)) | injected[clipped].reshape(-1))
        item["action_mask"][:16][mask] = 0
        if item["action_mask"].any():
            results.append(item)
    return results
