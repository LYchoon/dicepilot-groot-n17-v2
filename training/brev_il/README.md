# Brev BC continuation snapshot

This directory preserves the source and configuration used by the existing
2,888-episode BC run. `workspace/` is a source-only snapshot, not a Python
environment, Docker image, dataset, or checkpoint. Do not run the historical
launch scripts blindly: they retain their original paths and experiment IDs.

## Migration boundary

- Source instance: `ly`; destination: `dicepilot-l40s`, L40S 48 GB.
- Last saved optimizer step: **65,000**. Training stopped through its STOP flag.
- Step 65,000 validation has **not** run.
- Steps through 65,000 used effective batch 64; first new step **65,001** uses 4.
- Total budget stays 120,000. Learning rates, optimizer, scheduler, RNG, sampler,
  auxiliary heads, dataset split and source sampling are preserved.
- `migration/continue_batch4.py` is the prepared wrapper, **not yet GPU validated**.
  Use microbatch 4 initially. Smaller microbatches require preserving the original
  one-quarter teacher sampling ratio, not just changing gradient accumulation.
- No recovery episodes are mixed into this phase (`recovery_ratio=0`).

## Artifact locations

- Original 888 training episodes: the existing `weiwei23/dicepilot_*_sim_v2` HF datasets.
- Added 2,000 successful episodes and 44 retained recovery episodes:
  `LY0613/dicepilot-sim-augmentation-20261127`, revision
  `c161a0db3592b905c1d57e90cbc3f09f8ea99ffe`.
- Runtime assets and processor: `LY0613/dicepilot-runtime-assets-20261130`,
  revision `86569eb66d44031ebfe4eb014e3dc2255b530e8a`.
- Policy-only checkpoints 25,000 / 45,000 / 65,000 and experiment records:
  `LY0613/dicepilot-groot-n17-v2`, revision
  `b0eabae218fa27375118eb30c18254c7e9cf1373`.
- Only the complete resumable `last.pt` travels directly between hosts.

Detailed migration inventories and checkpoint audits are retained outside this
public repository, alongside the backups and HF datasets.
`environment_versions.json` records installed distribution versions; reinstall
dependencies rather than copying the old environment. The `gr00t` source is
vendored in the snapshot; its package name must not be fetched from unrelated PyPI projects.

## Resume validation required before long run

Rebuild dependencies, download pinned HF artifacts, restore dataset paths and
mounts, then load the full checkpoint. Verify optimizer/scheduler step 65,000,
the saved LR and RNG/sampler state. Measure batch-4 memory and throughput, save
and resume a short run again, and run the unchanged fixed evaluation cases.
Report seven-task scores excluding S0 and attach the step to the best score.
No destination GPU validation or successful restart is claimed by this snapshot.

## Rebuild and operate

On the destination, authenticate to HF using `hf auth login` with access to the
private datasets and gated NVIDIA models. Never place credentials in the repo.

```bash
cd ~/workspace/dicepilot-groot-n17-v2
cp -an training/brev_il/workspace/. ~/workspace/
docker build -t dicepilot-b:l40s training/brev_il
docker pull nvcr.io/nvidia/isaac-lab:3.0.0-beta2
# Run using an environment with huggingface_hub==0.36.2 installed:
HF_HUB_DISABLE_XET=1 python training/brev_il/download_models.py
HF_HUB_DISABLE_XET=1 python training/brev_il/download_data.py
```

The original simulator digest is
`sha256:970621075d00059c309f847fa835709de3fa634537407a7009c586c97893d218`.
Training keeps Python 3.12, torch 2.9.0+cu128, transformers 4.57.3,
torchcodec 0.8.0, and flash-attn 2.8.3. Simulator and training run sequentially
on GPU 0 of the new instance; no lab-server GPU is used.

For this migration, `smoke_migration.py` waits for the captured download log's
completion marker and the exact step-65000 checkpoint SHA-256. It runs a fresh
two-step smoke, a one-step resumed smoke, and the unchanged fixed evaluation.
It is a one-shot acceptance script, not a general checkpoint recovery tool.
Do not restart it blindly after a failure; inspect its logs and saved step first.

```bash
cd ~/workspace/dicepilot-groot-n17-v2/training/brev_il
python3 smoke_migration.py  # only on the prepared step-65000 destination
# After migration_passed.json confirms GPU resume and fixed cases:
nohup python3 -u resume_chain.py > ~/workspace/bc-l40s-chain.log 2>&1 < /dev/null &
tail -f ~/workspace/bc-l40s-chain.log
cat ~/workspace/dicepilot_il_120k_20261128/selection-excluding-S0.json
```

After the migration validation at 65,000, periodic validation is due every
12 hours, checked at 5,000-step training segment boundaries (so it may run up
to one segment later). Training completion always gets a final validation.
The 120,000-step optimizer budget and 1,000-step resumable saves are unchanged.
`validation_schedule.json` persists the clock across restarts; `throughput.json`
records measured segment speed including checkpoint/load overhead.
`weights/last.pt` contains resumable state; `weights/best-policy.pt` contains
the best trainable policy parameters and requires the pinned NVIDIA base.
The selection JSON records both latest and best steps, plus all seven task rates.
A `STOP` file in the training directory requests a stop at the next segment
boundary. This does not interrupt an optimizer step or make the cloud instance
stop billing.

An optional `extend_run.py` queues the requested extension to **250,000 total
optimizer steps** at the currently running segment's **70,000** boundary.
It uses a marked STOP request, waits for the existing chain lock, verifies the
saved optimizer/scheduler step, backs up the active configuration, and resumes
automatically. The extended cosine starts at exactly the saved 70,000 LR and
decays to zero at 250,000; it does not restart warmup or reset optimizer/RNG.
`extension_pending.json` distinguishes waiting from activated. Do not launch
duplicate extension jobs or remove its marked STOP while it is waiting.
