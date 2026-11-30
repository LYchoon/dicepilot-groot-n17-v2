# Thor adapters and checkpoint preparation

Status: CPU protocol tests only. No Thor login, CUDA inference, cameras, serial buses,
or physical SO-101 motion have been tested in this preparation session. These
commands are for the on-site operator; nothing here changes either training server.

## Environment

Use an isolated Python environment on Thor with its JetPack-compatible CUDA PyTorch.
Do **not** install a generic x86/CUDA PyTorch wheel or replace the working system
environment. The N1.7 source and its pinned dependencies must be installed following
[NVIDIA N1.7](https://github.com/NVIDIA/Isaac-GR00T/tree/n1.7-release).
Keep the resulting `git rev-parse HEAD` and `pip freeze` in the session metadata.
The model base revision is fixed to `373d34e2723d928870157d07dc216a19a624b5bb`.

```bash
cd ~/dicepilot_thor_20261130
mkdir -p recordings models snapshots
python preflight.py --storage recordings --output environment.json --probe-torch
python -m pip install pillow numpy opencv-python-headless safetensors huggingface_hub
python -m unittest discover -s . -p 'test_*.py' -v
```

For hardware use the LeRobot revision already calibrated on-site, recording its
package version in `hardware.lerobot_version`. This adapter supports the current
`so_follower`/`so_leader` module layout and recognizes the older module names, but
**refuses a serial backend without the audited `default_timeout` capability**.
Do not bypass that check: older Feetech SDKs need a bounded-I/O adapter audit first.
No automatic calibration or motor setup occurs. `bus.connect()` is used instead
of `robot.connect()` because the latter configures motors and changes torque.
The operator must independently confirm position mode, torque state, calibration,
and leader freedom. Closing this tool preserves torque; software stop is not an
electrical emergency stop.

## Obtain the existing BC checkpoint

```bash
hf auth login
hf download nvidia/GR00T-N1.7-3B \
  --revision 373d34e2723d928870157d07dc216a19a624b5bb \
  --include 'config.json' 'model.safetensors.index.json' 'model-*.safetensors' \
  --local-dir models/base
hf download LY0613/dicepilot-groot-n17-v2 \
  --include 'bc-15000.safetensors' 'processor/*' --local-dir models/dicepilot
python prepare_checkpoint.py models/dicepilot/bc-15000.safetensors snapshots
```

`prepare_checkpoint.py` also accepts a trusted local BC/history training `.pt`
containing `policy`. It hashes and reads one open file descriptor, so an atomic
replacement of the server's `last.pt` cannot mix two checkpoints. It writes only
trainable policy tensors into a new content-addressed `.safetensors` plus a JSON
manifest; optimizer state is not copied into the deployment artifact. It does not
write the source checkpoint. Prefer running this CPU export on a copied snapshot
or when server I/O budget permits. No export has been run on a training server here.
Do not point inference directly at a moving `last.pt`.

Set `policy.checkpoint` and `policy.checkpoint_sha256` from the output manifest.
`policy.kind` is `bc` or `history_future`; the latter requires an actual history
checkpoint, not BC weights with randomly initialized future tokens. Both load the
pinned base and original processor. The loader rejects wrong parameter-key sets.
Original BC loading and history token/mask helpers are copied without changes into
`reused/`; `reused/provenance.json` lists their source hashes. No teacher or training
optimizer is constructed during inference.

## No-motor N1.7 inference probe

Use two saved real RGB frames and six simultaneous measured normalized joint
positions (five joints in [-100,100], gripper in [0,100]); do not substitute radians
or degrees. Fill the hardware configuration before using the hardware controller.

```bash
python make_probe_request.py --side side.png --wrist wrist.png \
  --state <pan> <lift> <elbow> <wrist-flex> <wrist-roll> <gripper> \
  --prompt 'Move the red die.' --checkpoint-sha256 <snapshot-sha256> \
  --output probe_request.json
python policy_adapter.py --config real.json --request probe_request.json \
  --output inference_probe.json --repeats 3
```

This probe opens no motors. It records host/architecture, checkpoint and processor
hashes, raw decoded 16x6 predictions, four flow steps, eight executable actions, and
latencies. The initial-frame probe checks initial padding; on-site history testing
must additionally use captured t>16 windows. The probe is **not** evidence of task
success and cannot itself arm the robot.

## Configuration contract

Top-level `factory` is `hardware_adapter:factory`. In addition to the controller
configuration, provide:

```json
{
  "policy": {
    "kind": "bc",
    "base_dir": "models/base",
    "weights_dir": "models/dicepilot",
    "checkpoint": "snapshots/REPLACE.safetensors",
    "checkpoint_sha256": "REPLACE"
  },
  "hardware": {
    "motion_mode": "read_only",
    "motion_authorized": false,
    "checkpoint_sha256": "REPLACE",
    "lerobot_version": "REPLACE_WITH_INSTALLED_VERSION",
    "serial_timeout_ms": 10,
    "units": "lerobot_m100_100_gripper_0_100",
    "joint_names": ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"],
    "follower": {"port":"REPLACE","id":"REPLACE","calibration_file":"REPLACE.json","calibration_sha256":"REPLACE"},
    "leader": {"port":"REPLACE","id":"REPLACE","calibration_file":"REPLACE.json","calibration_sha256":"REPLACE"}
  },
  "cameras": {
    "side": {"device":"/dev/v4l/by-id/REPLACE_SIDE","width":640,"height":480,"fps":30,"color":"RGB"},
    "wrist": {"device":"/dev/v4l/by-id/REPLACE_WRIST","width":640,"height":480,"fps":30,"color":"RGB"}
  }
}
```

The camera configuration must match the actual devices; the displayed resolution
is the existing simulator input, not a claim that unknown cameras support it.
OpenCV PNG output is lossless RGB when decoded. Timestamps explicitly mean host
`grab()` completion, **not** exposure synchronization. Check physical frame rate,
side/wrist skew, image identity, crop and actual end-to-end cadence on-site.

`controller.motion_mode` must agree with `hardware.motion_mode`. Read-only and
commissioning modes do not load or call the policy. Commissioning requires explicit
on-site calibration and low-speed confirmations plus configured motion limits; it
permits only the controller's manual/retreat commissioning workflow and yields
invalid-test data, never autonomous success or expert training examples.

For policy mode, `real_validation_report` must identify a real Thor probe artifact
and SHA, matching checkpoint, `model_kind`, current Thor hostname, calibration
hashes and canonical configuration hash, plus completed on-site checks for mapping,
cameras, clutch, stopping and retreat. No passing report is supplied in this bundle.
`configuration_sha256(config)` hashes the whole configuration except the report
path and hardware arming fields. Camera, speed, waypoint, checkpoint or calibration
changes invalidate it. Set the intended final policy-mode config before generating
this hash. Site operator observations are still human attestations, not automatic
robot-success detection.

The serial backend is configured with <=20 ms packet timeout and zero read retries.
This bounds each packet wait, not total USB/OS scheduling time; measure actual I/O
latency before enabling policy. Follower and leader use independent locks. A short
follower-read collision raises `TransientBusBusy`: the controller records that tick
as not dispatched and does not replay its policy action. It does not queue or wait
for the port. Persistent contention beyond the on-site `motor_busy_max_ms` limit
faults; real serial timeouts remain faults.
Only one controller thread may write. There is no background motor writer, torque
handler, or simulation home pose.

## Change the checkpoint

Physical sessions deliberately reject hot checkpoint switches. While idle, quit
(the session preserves torque), choose a different immutable snapshot in the full
configuration, run its no-motor inference probe, and renew the matching on-site
report/config hash before starting a new session. This prevents an old model's
validation report from authorizing a new model. Mock sessions permit hot switching
for control-flow tests. Never swap a weight file underneath a running policy.

## First on-site sessions

`real.example.json` is a complete but intentionally non-runnable template. Copy it
to `real.json` and fill every REPLACE/null from actual device identification,
calibration and measured conservative limits. An empty retreat waypoint list means
hold; no simulated home is supplied. Do not copy the mock speeds or waypoints.

```bash
cp real.example.json real.json
# Edit real.json: ports, calibration IDs/hashes, camera identities, safety limits.
python cli.py run --config real.json --output recordings/readonly-001 --seconds 30
python cli.py check recordings/readonly-001
```

For low-speed commissioning, set both motion modes to `commissioning`, set
`motion_authorized`, `onsite_calibration_confirmed` and
`onsite_low_speed_confirmed` true only after checking those conditions. Fill the
actual conservative controller limits and on-site waypoints. Start a new session:

```bash
python cli.py run --config real.json --output recordings/commission-001
# Another terminal:
python cli.py command --session recordings/commission-001 commission \
  --args '{"task":"L1","prompt":"Commissioning only; not a scored trial"}'
```

Follow the controller README for leader alignment/clutch, done/retreat and stop
checks. Commissioning disables model execution and all its episodes are excluded
from training and task-success statistics. After safely returning to idle, quit.
Set both modes to `policy` in the intended final configuration, run the actual Thor
inference probe, then generate a report template:

```bash
python prepare_validation_report.py --config real.json --probe inference_probe.json \
  --output real_validation.json
```

This helper fills hashes and identities, but leaves **all checks false**. The
on-site operator records only checks actually passed and their notes. No automated
or mock result substitutes for those physical checks. The gate refuses policy
motion until all required checks and identities match. Start a new collection
session only then. Every new checkpoint needs its own matching inference evidence;
calibration/camera/waypoint changes require the corresponding rechecks.
