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
