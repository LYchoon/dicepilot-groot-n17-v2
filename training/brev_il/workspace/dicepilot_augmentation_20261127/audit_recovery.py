"""Verify recovery provenance and publish the phase-two manifest atomically."""
import collections
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

root = Path("/aug/recovery")
out = root / "il_manifest_2938"
out.mkdir(exist_ok=True)
base_path = Path("/aug/il_manifest_2888/episodes.json")
base = json.loads(base_path.read_text())
entries = list(base)
seen = {r["layout"] for r in base}
quotas = json.loads((root / "quota.json").read_text())["quotas"]
assert sum(quotas.values()) == 50
next_episode = {source: max(r["episode"] for r in base if r["source"] == source) + 1
                for source in ("l12", "rot", "l3")}
counts = collections.Counter()
interventions = collections.Counter()
all_outcomes = collections.Counter()
all_interventions = collections.Counter()
total_attempts = 0
incomplete_attempts = 0
displacements_mm = []
rotations_deg = []


def full_decode(path, required):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height) == (640, 480)
        assert abs(float(stream.average_rate) - 30) < 1e-6
        assert sum(1 for _ in container.decode(stream)) == required


for kind, quota in quotas.items():
    dataset = root / kind / "dataset"
    info = json.loads((dataset / "meta/info.json").read_text())
    labels = {r["episode_index"]: r for r in map(json.loads, (dataset / "dicepilot/episodes.jsonl").read_text().splitlines())}
    meta = {r["episode_index"]: r for file in (dataset / "meta/episodes").rglob("*.parquet")
            for r in pq.read_table(file).to_pylist()}
    assert len(labels) == len(meta) == info["total_episodes"] == quota
    frames_total = 0
    found = set()
    video_requirements = {}
    archived_count = 0
    for path in (root / kind / "attempts").glob("*/metadata.json"):
        attempted = json.loads(path.read_text())
        all_outcomes[attempted["outcome"]] += 1
        all_interventions[attempted["reason"]] += 1
        total_attempts += 1
        archived_count += 1
    event_file = root / kind / "events.jsonl"
    if event_file.exists():
        events = [json.loads(line) for line in event_file.read_text().splitlines()]
        starts = {(e["seed"], e["attempt"]) for e in events if e["event"] == "policy_start"}
        finished = {(e["seed"], e["attempt"]) for e in events if e["event"] == "completed"}
        incomplete_attempts += len(starts - finished)
        assert len(starts) >= archived_count
        total_attempts += len(starts) - archived_count
    excluded = root / kind / "excluded_layouts.jsonl"
    if excluded.exists():
        total_attempts += len(excluded.read_text().splitlines())
    for file in sorted((dataset / "data").rglob("*.parquet")):
        table = pq.read_table(file)
        ids = table["episode_index"].to_numpy()
        for ep in np.unique(ids).tolist():
            indices = np.flatnonzero(ids == ep)
            data = table.take(indices)
            rec, index = labels[ep], meta[ep]
            n = len(indices)
            assert ep not in found and n == rec["length"] == index["length"]
            found.add(ep)
            assert np.array_equal(data["frame_index"].to_numpy(), np.arange(n))
            assert np.all(np.diff(indices) == 1)
            assert np.allclose(data["timestamp"].to_numpy(), np.arange(n) / 30, atol=1e-5)
            assert not np.asarray(data["annotation.injected"].to_pylist()).any()
            assert rec["recovery"] and rec["dataset_control_source"] == "expert_only" and rec["report"]["success"]
            digest = hashlib.sha256(np.around(np.asarray(rec["layout"], dtype="<f8"), 6).tobytes()).hexdigest()
            assert digest == rec["layout_hash"] and digest not in seen and int(digest[:12], 16) % 100 < 80
            seen.add(digest)
            attempt = Path(rec["prefix_path"])
            report = json.loads((attempt / "metadata.json").read_text())
            assert report["dataset_episode"] == ep and report["outcome"] == "success"
            assert report["final_report"]["success"] and not report["prefix_reports"][-1]["report"]["success"]
            assert report["task"] == rec["task"] and report["instruction"] == rec["instruction"]
            assert report["policy"] == rec["policy_source"] == "bc15000"
            assert report["policy_checkpoint_sha256"] == rec["policy_checkpoint_sha256"]
            assert report["collector_sha256"] == rec["collector_sha256"]
            source_snapshot = root / "source_versions" / (rec["collector_sha256"] + ".py")
            assert hashlib.sha256(source_snapshot.read_bytes()).hexdigest() == rec["collector_sha256"]
            prefix_length = report["intervention_index"]
            target = report["task"]["target"]
            initial = report["initial_state"]
            intervention = report["intervention_state"]
            displacement = np.linalg.norm(np.asarray(initial["dice_pos"])[target] -
                                          np.asarray(intervention["dice_pos"])[target]) * 1000
            q0 = np.asarray(initial["dice_quat"])[target]
            q1 = np.asarray(intervention["dice_quat"])[target]
            angle = np.degrees(2 * np.arccos(np.clip(abs(q0 @ q1) /
                               (np.linalg.norm(q0) * np.linalg.norm(q1)), 0, 1)))
            displacements_mm.append(float(displacement))
            rotations_deg.append(float(angle))
            assert report["control_source"] == [
                {"source": "bc15000", "start": 0, "end": prefix_length},
                {"source": "expert", "start": prefix_length, "end": prefix_length + n}]
            with np.load(attempt / "trajectory.npz") as arrays:
                assert arrays["policy_state"].shape == arrays["policy_action"].shape == (prefix_length, 6)
                assert np.isfinite(arrays["policy_state"]).all() and np.isfinite(arrays["policy_action"]).all()
                for column, key in [("observation.state", "state"), ("action", "action"),
                                    ("privileged.dice_pos", "dice_pos"), ("privileged.dice_quat", "dice_quat")]:
                    values = np.asarray(data[column].to_pylist())
                    expected = arrays["expert_" + key].reshape(n, -1)
                    assert np.array_equal(values, expected) and np.isfinite(values).all()
                assert np.allclose(arrays["expert_state"][0], report["intervention_state"]["state"])
                assert np.allclose(arrays["expert_dice_pos"][0], report["intervention_state"]["dice_pos"])
            cameras = {}
            for camera in ("side", "wrist"):
                full_decode(attempt / (camera + ".mp4"), prefix_length + n)
                key = "observation.images." + camera
                prefix = "videos/" + key
                path = dataset / info["video_path"].format(
                    video_key=key, chunk_index=index[prefix + "/chunk_index"], file_index=index[prefix + "/file_index"])
                offset = round(30 * index[prefix + "/from_timestamp"])
                video_requirements[path] = max(video_requirements.get(path, 0), offset + n)
                cameras[camera] = [str(Path("/augmentation") / path.relative_to("/aug")), offset]
            source = "l12" if kind in ("l1", "l2") else "rot" if kind in ("cw", "ccw") else "l3"
            entries.append(dict(source=source, episode=next_episode[source], dataset_episode=ep,
                                augmentation_dataset="recovery_" + kind, recovery=True, split="train",
                                intervention_kind=report["reason"], policy_source="bc15000",
                                policy_checkpoint_sha256=report["policy_checkpoint_sha256"],
                                prefix_archive=str(Path("/augmentation") / attempt.relative_to("/aug")),
                                intervention_frame=prefix_length, control_source="expert_only",
                                layout=digest, length=n, file=str(Path("/augmentation") / file.relative_to("/aug")),
                                start=int(indices[0]), cameras=cameras, instruction=rec["instruction"]["text"],
                                task=rec["task"]))
            next_episode[source] += 1
            counts[kind] += 1
            interventions[report["reason"]] += 1
            frames_total += n
    assert found == set(labels) == set(meta) and frames_total == info["total_frames"]
    for path, required in video_requirements.items():
        full_decode(path, required)
    print("RECOVERY_AUDITED", kind, counts[kind], flush=True)
assert entries[:len(base)] == base and len(entries) == 3190
assert collections.Counter(r["split"] for r in entries) == {"train": 2938, "validation": 143, "test": 109}
assert len({(r["source"], r["episode"]) for r in entries}) == len(entries)
(out / "episodes.tmp").write_text(json.dumps(entries, ensure_ascii=False))
(out / "episodes.tmp").replace(out / "episodes.json")
report = dict(all_passed=True, recovery_count=50, recovery_successes=50,
              counts=dict(counts), interventions=dict(interventions),
              total_attempts=total_attempts, outcomes=dict(all_outcomes),
              incomplete_attempts=incomplete_attempts,
              all_interventions=dict(all_interventions),
              splits=dict(collections.Counter(r["split"] for r in entries)),
              object_perturbed_recoveries=sum(d > 3 or a > 5 for d, a in
                                             zip(displacements_mm, rotations_deg)),
              target_displacement_mm_quantiles=np.quantile(displacements_mm, [0, .5, .9, 1]).tolist(),
              target_rotation_deg_quantiles=np.quantile(rotations_deg, [0, .5, .9, 1]).tolist(),
              manifest_sha256=hashlib.sha256((out / "episodes.json").read_bytes()).hexdigest(),
              base_manifest_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest())
report["human_video_review_pending"] = True
(out / "automated_summary.tmp").write_text(json.dumps(report, indent=2))
(out / "automated_summary.tmp").replace(out / "automated_summary.json")

