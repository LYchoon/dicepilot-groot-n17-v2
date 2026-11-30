# BC continuation: total 120,000 optimizer updates

This experiment starts only after the existing reward-v2 PPO completes iteration 100, final fixed-50 validation, normal exit, and `pending_evaluation=false`. PPO weights are never loaded. Initialization is the original full BC15000 checkpoint, including auxiliary heads, AdamW states and RNG. Its policy is checked against the original BC15000 candidate.

Budget: **15,000 existing + 105,000 additional = 120,000**. Effective batch remains 64 (microbatch 8, accumulation 8). No precise cross-project epoch matching is claimed. The community repository's batch is 8; its reported successes are not results reproduced here.

The original trainable modules and online frozen VGGT-Omega/CLIP auxiliary supervision remain enabled. Normalization and heldout splits remain unchanged. New base learning rates are 2e-6 for the trainable backbone and 2e-5 for action/auxiliary heads. Original optimizer steps are preserved; scheduler base rates and current rates are explicitly reset after loading. Cosine decay ends at total step 120,000. Previous/current rates are logged. Changing budget.json to 240,000 is an explicit later extension, not automatic; it extends the cosine horizon and recomputes current LR while retaining optimizer state.

Phase 1 uses 2,888 training episodes. At total step 25,000 its full checkpoint and policy are pinned. Every further 10,000-update evaluation boundary can switch to the independently audited 600 recovery episodes (3,488 total). A second full phase-1 endpoint is pinned before switching. If recovery is not ready, training continues on 2,888. Phase 2 proposes 80% ordinary and 20% recovery samples; each group samples l12/rot/l3 equally, then episodes and frames uniformly. Invalid windows retain the original action masking. Actual accepted counts and phase/manifest hash are stored in checkpoints.

Fixed-50 validation uses the original episode/layout/seed identities, four flow steps and eight executed actions, without extra Gaussian exploration. It runs at baseline 15,000, then 25,000, 35,000, ..., 115,000 and 120,000. Per-task/overall/macro/S0-excluded reports are in stats/. Best score always has its step, with earliest step winning ties. Historical BC15000 score 12/50 (24%) remains separately identified from the new simulator baseline.

Before the long run: new-data decode/teacher smoke, five real optimizer updates, atomic save, one resumed update, four-case simulation evaluation, and mini_audit.json. Those six updates count toward the 105,000. The chain then waits for independent review marker mini_review_passed. No long segment starts before it exists.

Resumable last is atomically saved every 1,000 updates; candidate policy only at evaluation targets. Best/last plus phase checkpoints are retained with hard links, not redundant copies. Validation is bounded to 40 minutes, with one retry after restarting only the dedicated project simulator. A failure writes needs_attention to status.json; rerun the same chain to resume. STOP prevents the next stage but does not forcibly interrupt an already executing training segment.

Run: tmux dicepilot-il-120k. Status: status.json. Logs: chain.log. Budget: budget.json. Source metadata: preflight.json. Mini results: mini_audit.json. Selection: selection.json. The old 20,000-step waiting chain is stopped and backed up.

Reference: https://github.com/VShirokun/gr00t-on-4090 (author-reported community experiment, not our benchmark). Its 600-episode recovery-containing set has 30% deliberately failed grasps; that is about 180 recovery episodes, not 600. Our 600 multi-task recovery target is our own budget. NVIDIA recommends iterative corrective data in https://github.com/NVIDIA/Isaac-GR00T/blob/main/FAQ.md#data-strategy--volume.
