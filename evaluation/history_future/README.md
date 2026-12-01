# Lab history/future checkpoint evaluation

Copied from the lab history/future experiment. The native GR00T Python files,
v2 model builder, auxiliary definitions and statistics were compared to the
Brev snapshot and are identical. Keep the original history packing, 196 future
tokens, four flow steps, eight executed actions, decoder and per-case RNG.

Only inference construction changes: omit the redundant BC15000 initializer,
future teachers and optimizer. The strict checkpoint loader requires **all**
trainable parameters (including history identity and future heads); unchanged
frozen parameters still come from the same pinned NVIDIA base. No history or
future tokens are dropped to fit memory.

Results go in a separate history-evaluation directory. Run four-case smoke
before the full original 45 non-S0 cases. `history_eval_job.py` queues evaluation
at a saved BC segment boundary and resumes BC after evaluation, including on
evaluation failure. It never changes lab training or the BC checkpoint/score.
