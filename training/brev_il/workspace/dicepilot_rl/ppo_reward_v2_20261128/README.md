# Geometry reward v2 experiment

The policy starts from the full BC step-15000 model with a new critic, actor optimizer and critic optimizer. The Gaussian exploration standard deviation remains 0.03 in normalized action units, with four flow integration steps and eight executed actions. The run targets 100 iterations and evaluates the original fixed 50 cases every ten iterations. The dataset, layouts, seeds, physical success conditions and 15-tick success streak are unchanged.

The potential is 0.7 G + 0.3 [(1-g) N + g (1+R)]. N = exp(-gripper_distance/0.055), R = smoothstep((gripper_distance-0.02)/0.04), and g smoothly approaches one when position, height and orientation enter their task tolerances. The +1 stage offset prevents losing the proximity bonus when placement becomes complete. With g=1, retreat increases potential.

Position score is exp(-position_error/0.065). Orientation score is 1-angle/pi. G weights position/orientation 0.5/0.5 for L2, rotation and L3, and 0.8/0.2 for L1.

- L1 position measures distance to the target zone's admissible centre region, accounting for the die's current yaw and footprint. Orientation measures tilt from a resting face.
- L2 position measures distance to the legal mat xy region and resting height. It assigns no specific xy destination. Orientation uses only the requested top-face normal against world +z, leaving yaw free.
- Rotation additionally uses the requested clockwise or counter-clockwise yaw change relative to reset.
- L3 position measures distance to the slot's admissible centre region and resting height. Its requested top and front normals uniquely define the target rotation. Orientation error is the SO(3) geodesic angle.

Reward remains potential difference +5 for first sustained success -0.00025 per executed physics tick, with gamma=1. A successful terminal transition now uses final potential zero, matching zero value bootstrap. This is an explicit additional change from reward v1. Time limits retain potential and bootstrap their final value. Success criteria remain in the existing check_success function.

Pure numerical checks cover all 24 L3 rotations, L2 yaw invariance and legal-region translation, both rotation directions across wrapped yaw, monotonic pose/position/placement improvements at multiple fixed gripper distances, approach versus retreat, and successful terminal/timeout handling. preflight.json records equality of the 50 evaluation case identities.

Artifacts reside in long_run. best.pt is selected by full-task validation success, and last.pt includes critic, optimizer and RNG states. The simulator uses its own run/env.sock. The independent watchdog handles simulator transport stalls without operating on the augmentation container.
