import collections
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/aug")
OUT = ROOT / "il_manifest_2888"
OUT.mkdir(exist_ok=True)
old_path = Path("/data_index.json")
original = json.loads(old_path.read_text())
entries = json.loads(old_path.read_text())
seen = {r["layout"] for r in original}
assert collections.Counter(r["split"] for r in original) == {"train": 888, "validation": 143, "test": 109}
summary = {}
next_episode = {"l12": 240, "rot": 300, "l3": 600}
for name, expected in [("l1", 300), ("l2", 300), ("cw", 300), ("ccw", 300),
                       ("s0", 200), ("s1", 200), ("s2", 200), ("s4", 200)]:
    folder = ROOT / name
    info = json.loads((folder / "meta/info.json").read_text())
    labels = {r["episode_index"]: r for r in map(json.loads, (folder / "dicepilot/episodes.jsonl").read_text().splitlines())}
    meta = {r["episode_index"]: r for f in sorted((folder / "meta/episodes").rglob("*.parquet"))
            for r in pq.read_table(f).to_pylist()}
    assert info["fps"] == 30 and len(labels) == len(meta) == info["total_episodes"] == expected
    found = set()
    total = 0
    video_requirements = {}
    for file in sorted((folder / "data").rglob("*.parquet")):
        table = pq.read_table(file)
        ids = table["episode_index"].to_numpy()
        for ep in np.unique(ids).tolist():
            indices = np.flatnonzero(ids == ep)
            data = table.take(indices)
            rec, row = labels[ep], meta[ep]
            n = len(indices)
            assert ep not in found and n == rec["length"] == row["length"]
            found.add(ep)
            assert np.all(np.diff(indices) == 1)
            assert np.array_equal(data["frame_index"].to_numpy(), np.arange(n))
            assert np.allclose(data["timestamp"].to_numpy(), np.arange(n) / 30, atol=1e-5)
            for key in ("observation.state", "action"):
                values = np.asarray(data[key].to_pylist())
                assert values.shape == (n, 6) and np.isfinite(values).all()
            assert not np.asarray(data["annotation.injected"].to_pylist()).any()
            assert rec["report"]["success"] and rec["train_eligible"]
            layout = hashlib.sha256(np.around(np.asarray(rec["layout"], dtype="<f8"), 6).tobytes()).hexdigest()
            assert layout == rec["layout_hash"] and int(layout[:12], 16) % 100 < 80
            assert layout not in seen
            seen.add(layout)
            cameras = {}
            for cam in ("side", "wrist"):
                key = "observation.images." + cam
                prefix = "videos/" + key
                path = folder / info["video_path"].format(video_key=key, chunk_index=row[prefix + "/chunk_index"],
                                                        file_index=row[prefix + "/file_index"])
                offset = round(30 * row[prefix + "/from_timestamp"])
                assert abs(row[prefix + "/to_timestamp"] * 30 - (offset + n)) < 0.01
                video_requirements[path] = max(video_requirements.get(path, 0), offset + n)
                cameras[cam] = [str(Path("/augmentation") / path.relative_to(ROOT)), offset]
            source = "l12" if name in ("l1", "l2") else "rot" if name in ("cw", "ccw") else "l3"
            episode = next_episode[source]
            next_episode[source] += 1
            entries.append(dict(source=source, episode=episode, dataset_episode=ep,
                                augmentation_dataset=name, split="train", layout=layout, length=n,
                                file=str(Path("/augmentation") / file.relative_to(ROOT)),
                                start=int(indices[0]), cameras=cameras,
                                instruction=rec["instruction"]["text"], task=rec["task"]))
            total += n
    assert found == set(labels) == set(meta) and total == info["total_frames"]
    decoded = 0
    for path, required in video_requirements.items():
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert stream.width == 640 and stream.height == 480 and abs(float(stream.average_rate) - 30) < 1e-6
            count = 0
            for frame in container.decode(stream):
                count += 1
            assert count >= required, (path, count, required)
            decoded += count
    summary[name] = dict(episodes=expected, frames=total, decoded_video_frames=decoded,
                         metadata_sha256=hashlib.sha256((folder / "dicepilot/episodes.jsonl").read_bytes()).hexdigest())
    (OUT / "audit_progress.json").write_text(json.dumps(summary, indent=2))
    print("AUDITED", name, summary[name], flush=True)
assert len(entries) == 3140
assert entries[:len(original)] == original
assert len({(r["source"], r["episode"]) for r in entries}) == len(entries)
assert collections.Counter(r["split"] for r in entries) == {"train": 2888, "validation": 143, "test": 109}
(OUT / "episodes.json").write_text(json.dumps(entries, ensure_ascii=False))
report = dict(sources=summary, splits=dict(collections.Counter(r["split"] for r in entries)),
              frames_by_split={s: sum(r["length"] for r in entries if r["split"] == s)
                               for s in ("train", "validation", "test")},
              original_manifest_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
              manifest_sha256=hashlib.sha256((OUT / "episodes.json").read_bytes()).hexdigest(),
              normalization="Reuse BC15000 processor/statistics unchanged",
              original_rows_unchanged=True, all_new_videos_fully_decoded=True)
(OUT / "summary.json").write_text(json.dumps(report, indent=2))
print("MANIFEST_COMPLETE", report, flush=True)
