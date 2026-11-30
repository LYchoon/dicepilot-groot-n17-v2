# Independent review — Thor preparation

Status: **PASS for offline software preparation**, after fixes and retests. No physical robot, Thor CUDA inference, serial calibration or physical task success has been tested. This review is not a motor-authorization report.

## Executed evidence

- `python -m unittest discover -v`: 31 tests passed. Tests include asynchronous blocked inference, stop/recover ordering, late replies, alignment hold, short/stale state, stale camera, cancel mid-chunk, reset history, real policy request format, initial-frame capture race, checkpoint gate isolation, interrupted journals, recorder overflow, damaged PNGs, expert/future boundaries, commissioning exclusion from scored groups, and transient bus contention versus actual I/O failure.
- A separate live local CLI test deliberately blocked camera reads for five seconds. Control entered `camera_stale`; bounded shutdown returned in about 2.8 seconds and recorded `shutdown_io_timeout`. No hardware was connected.
- Independent `test_runs/review_final`: continuous synthetic capture for 5.969 seconds, 170 dual-camera frame pairs, 10 dropped 30 Hz slots explicitly recorded, integrity check passed, 36 human-supervision windows exported. Policy request history IDs/timestamps, follower/leader read spans and actual dispatch fields were read back.
- Synthetic end-to-end events completed policy → takeover → alignment → human → human-reported done → scripted retreat → idle. Statistics correctly showed autonomous success 0, one mock human recovery, separate return-to-standby, and 1.719 seconds of human control. This demonstrates bookkeeping only, not robotic success.
- Final static review verified per-episode/idle image folders, matching checkpoint identities, full configuration hash, Thor inference artifact identity/hash, and processor/normalization file hashes at the hardware gate. On-site flags remain false in the supplied template.

## Findings fixed before sign-off

1. A queued recover could override a same-cycle stop. Stop now dominates the complete command batch.
2. Short joint arrays could silently truncate the motor target through `zip`. Observations/configurations now require six finite values and freshness checks.
3. A hung request could permit a new policy episode that never received inference. New starts reject outstanding hung inference; the operator restarts the local service into a new recording session.
4. Capture could replace the declared episode initial frame during start. Initial frame/index/history are now initialized atomically.
5. Human success later corrected to failure, or lacking episode closure, could enter export. Such episodes are now excluded pending review.
6. Missing future human coverage could leave a future mask valid. Continuous human dispatch coverage is now required, including source and episode boundaries.
7. An image with only a PNG header could pass integrity checks. Images are now actually decoded/verified.
8. Physical checkpoint hot-switching could retain a previous checkpoint's authorization. Physical switching now requires idle shutdown, a new immutable checkpoint configuration, matching inference evidence and a fresh session.
9. Normal serial read/write contention could cause an unnecessary fault. Follower/leader locks are separate; a specific transient-busy condition skips that target, records no dispatch, and has a bounded persistent-busy deadline. Actual serial errors still fault.
10. Commissioning episodes could enter scored task groups and affect recovery statistics. They are now counted separately as `commissioning_episodes_excluded`; recording and control durations remain accounted for.

## Limits and remaining on-site work

The synthetic camera is 96×64 and has simple compressible content. Its capacity estimate is **not** a 480×640 real-camera storage estimate. Windows scheduling also dropped slots: no stable 30 Hz claim is made. Run a real-camera short recording on Thor and inspect frame rate/skew, dropped frames, disk throughput and capacity before collecting 1–2 hours.

Packet timeouts and bounded software shutdown are not hard real-time USB/OS guarantees. No torque change is issued on software stop or disconnect. Measure actual bus timing, holding behavior and the physical emergency-stop procedure on-site. A stuck inference or sensor worker is handled by holding/faulting and restarting the local service; it is not killed and silently reused.

The N1.7 model loader and decoder reuse existing source, but real checkpoint loading, GPU kernels, latency and t>16 history inference on Thor remain untested. No test in this review permits motor execution.

## Acceptance checks

- Exactly one follower motor writer. Policy, leader and scripted routes only supply proposals.
- Stop/takeover/cancel invalidate queued actions and outstanding inference, even while inference blocks; late replies cannot cross request or episode identity.
- Leader alignment holds follower and is marked transition. Human control begins only after explicit clutch/alignment; no automatic return to policy.
- Done records human judgement independently of safe scripted retreat. Cancel with unknown path/object state holds. No simulated home fallback.
- Checkpoint switching is idle-only; physical execution requires target-specific configuration and real inference validation, never a mock-derived approval.
- Continuous side/wrist capture has monotonic timestamps, camera identity, dropped-frame records and episode-local 30 Hz history, independent of inference cadence.
- Record observed leader/follower state, raw proposed and limited/applied commands, source and events; reject non-finite targets. Preserve failures and interrupted episodes.
- Expert export selects only accepted successful human actions. Action chunks cannot cross source/episode boundaries; future targets cannot reach transition/scripted return; earlier policy observations may remain legal history.
- Seven-task, checkpoint-specific statistics exclude S0; autonomous success excludes takeover, recovery denominator includes failed takeovers, recording duration is separate from expert duration.
- Short real/mock recording is read back and checked; capacity estimate is based on measured bytes, not assumed compression.

## Physical validation still required

Thor installation/inference, calibrated serial ports and joint units, camera identities and timing, leader/follower alignment, actual stop/torque behavior, on-site low-speed retreat waypoints and a complete physical takeover episode remain field tests. Software tests must not be reported as physical success.


Repository note: local test recordings are not committed. Reproduce them with the mock commands; test_runs paths in reports refer to development-time evidence.
