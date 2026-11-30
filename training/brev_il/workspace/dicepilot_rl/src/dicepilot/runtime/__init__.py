"""Whole-loop runtime shared by the simulator and the real arm (docs/Real_Arm_Port_Plan_v0.1.md, R0 item 1).

  loop_runner.LoopRunner   the loop (look -> System 2 -> decisions -> approach -> policy -> look again), backend-free
  sim_backend.SimBackend   the Isaac scene behind the backend interface (import only after the AppLauncher started)
  dicepilot.real.env       the real SO-ARM101 + cameras behind the same interface
"""
