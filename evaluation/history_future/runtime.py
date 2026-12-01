"""Inference construction using the unchanged pinned native model builder."""
import json
from pathlib import Path
import torch
from v2_model import load_models
from future_action_head import install
from history_inputs import HistoryIdentity


def build(root):
    policy, processor, unused_heads, unused_teachers = load_models(
        json.loads((Path(root)/'native/v2_statistics.json').read_text()))
    install(policy.action_head)
    policy.history_identity = HistoryIdentity().cuda()
    # evaluate_history.load_bc requires the checkpoint to cover EVERY trainable
    # parameter, including all BC15000 changes and the new history/future heads.
    # Frozen parameters come from the identical pinned base; no teacher, BC
    # initializer or optimizer is required for inference.
    del unused_heads, unused_teachers
    torch.cuda.empty_cache()
    return policy, processor
