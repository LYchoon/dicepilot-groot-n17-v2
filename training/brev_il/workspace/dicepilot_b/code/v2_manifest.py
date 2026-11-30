"""Validate v3 episode/video indexing and compute train-only GR00T statistics."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def split_for(layout):
    digest = hashlib.sha256(np.around(np.asarray(layout, dtype="<f8"), 6).tobytes()).hexdigest()
    bucket = int(digest[:12], 16) % 100
    return digest, "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def stats(rows):
    array = np.concatenate(rows)
    return {k: value.tolist() for k, value in {
        "min": array.min(0), "max": array.max(0), "mean": array.mean(0),
        "std": array.std(0), "q01": np.quantile(array, .01, axis=0),
        "q99": np.quantile(array, .99, axis=0),
    }.items()}


def prepare(root):
    entries, states, actions, relative = [], [], [], []
    for name in ("l12", "rot", "l3"):
        folder = root / "data" / name
        info = json.loads((folder / "meta/info.json").read_text())
        labels = {r["episode_index"]: r for line in (folder / "dicepilot/episodes.jsonl").read_text().splitlines()
                  if (r := json.loads(line))}
        meta = {r["episode_index"]: r for file in sorted((folder / "meta/episodes").rglob("*.parquet"))
                for r in pq.read_table(file).to_pylist()}
        seen = set()
        frames = 0
        for file in sorted((folder / "data").rglob("*.parquet")):
            table = pq.read_table(file, columns=["episode_index", "frame_index", "observation.state", "action", "annotation.injected"])
            ids = table["episode_index"].to_numpy()
            for ep in np.unique(ids).tolist():
                indices = np.flatnonzero(ids == ep)
                data = table.take(indices)
                frame = data["frame_index"].to_numpy()
                row, label = meta[ep], labels[ep]
                length = len(indices)
                assert ep not in seen and length == row["length"] == label["length"]
                assert np.array_equal(frame, np.arange(length)) and np.all(np.diff(indices) == 1)
                seen.add(ep)
                frames += length
                layout, split = split_for(label["layout"])
                cameras = {}
                for cam in ("side", "wrist"):
                    key = "observation.images." + cam
                    prefix = "videos/" + key
                    path = folder / info["video_path"].format(video_key=key, chunk_index=row[prefix+"/chunk_index"], file_index=row[prefix+"/file_index"])
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    cameras[cam] = [str(path.relative_to(root)), round(info["fps"] * row[prefix+"/from_timestamp"])]
                entries.append(dict(source=name, episode=ep, split=split, layout=layout, length=length,
                                    file=str(file.relative_to(root)), start=int(indices[0]), cameras=cameras,
                                    instruction=label["instruction"]["text"], task=label["task"]))
                if split != "train":
                    continue
                state, action = [np.asarray(data[k].to_pylist(), dtype=np.float32) for k in ("observation.state", "action")]
                good = np.asarray(data["annotation.injected"].to_pylist()).reshape(-1) == 0
                assert np.isfinite(state).all() and np.isfinite(action).all()
                states.append(state)
                actions.append(action[good])
                horizon = np.arange(length - 15)[:, None] + np.arange(16)
                horizon = horizon[good[horizon].all(1)]
                relative.append(action[horizon, :5] - state[horizon[:, :1], :5])
        assert seen == set(labels) == set(meta) and len(seen) == info["total_episodes"] and frames == info["total_frames"]
    state_action = {}
    for name, rows in [("state", states), ("action", actions)]:
        state_action[name] = {key: stats([x[:, sl] for x in rows]) for key, sl in
                              [("single_arm", slice(5)), ("gripper", slice(5, 6))]}
    state_action["relative_action"] = {"single_arm": stats(relative)}
    for filename, payload in [("v2_statistics.json", {"new_embodiment": state_action}), ("episodes.json", entries)]:
        tmp = root / (filename + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False))
        tmp.replace(root / filename)


if __name__ == "__main__":
    prepare(Path.cwd())
