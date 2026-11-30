# Scope and reference boundaries

Prepared for the 2026-11-30 DicePilot SO-101 session. This package is software preparation; no Jetson Thor, leader, follower or physical camera has been connected during development. Existing server training, checkpoint files and datasets must remain untouched.

- NVIDIA real evaluation: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/12-real-evaluation.html — reuse the policy-server / robot-client separation, adapting the model implementation to DicePilot N1.7.
- NVIDIA operation: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/08-operating-so101.html — use calibrated SO-101 leader/follower and separately identified cameras. Calibration and physical alignment are site-specific.
- Thor HIL: https://github.com/kabilankb/so101-cosmos-nano-policy/tree/cosmos-edge/edge/thor-hil — architectural reference only. Its Cosmos model, stacked image format, 32-action chunk and normalization are not DicePilot settings. HIL results do not establish physical robot success.
- HG-DAgger: https://arxiv.org/abs/1810.02890 — human takeover and corrective trajectories inform this collection workflow. This package does not claim to implement the paper's learned uncertainty-based intervention threshold.

Local reuse sources are `../dicepilot-groot-n17-v2/infer.py` (original BC N1.7 loader and action decoder) and `../history_future_20261129/` (history/future variant). Changes must be isolated here; do not patch a live trainer to deploy this tool.

User-provided hardware information is currently unavailable. SSH address, JetPack/CUDA/PyTorch compatibility, serial device IDs, calibration files, camera identities and safe retreat waypoints remain on-site inputs. No mock test may be described as physical deployment validation. Human `done` is a human judgment, not an objective vision-based success detector.
