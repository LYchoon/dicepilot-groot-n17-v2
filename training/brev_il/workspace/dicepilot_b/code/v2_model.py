"""Build the native dice policy and route both auxiliary losses through its image tokens."""
import json
from pathlib import Path

import torch
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from v2_auxiliary import AuxiliaryHeads, Teachers, unfreeze_backbone


def load_models(stats):
    storage = Path("/mnt/HDD3/LY/dicepilot_groot_20261117")
    original = json.loads((storage / "base_model.json").read_text())["snapshot"]
    template = storage / "runs/train_20261117T123955Z/checkpoint-2000/processor_config.json"
    kwargs = json.loads(template.read_text())["processor_kwargs"]
    modality = kwargs["modality_configs"]["new_embodiment"]
    modality["video"]["modality_keys"] = ["side", "wrist"]
    kwargs.update(modality_configs={"new_embodiment": modality}, color_jitter_params=None,
                  statistics=stats)
    processor = Gr00tN1d7Processor(**kwargs)
    processor.train()
    policy = Gr00tN1d7.from_pretrained(original, local_files_only=True).cuda().train()
    unfreeze_backbone(policy)
    heads = AuxiliaryHeads(policy.config.backbone_embedding_dim).cuda()
    teachers = Teachers(Path("teachers")).cuda()
    return policy, processor, heads, teachers


def compute_losses(policy, processor, heads, teachers, items):
    # Supervise one quarter of each microbatch; native actions use every sample.
    count = max(1, len(items) // 4)
    images = torch.stack([torch.stack(x["vlm_content"]["images"]) for x in items[:count]]).cuda()
    targets = teachers(images)
    inputs = processor.collator(items)["inputs"]
    obs, actions = policy.prepare_input(inputs)
    features = policy.backbone(obs)
    action = policy.action_head(features, actions)["loss"]
    geom, sem = heads(features.backbone_features[:count], features.image_mask[:count], obs.image_grid_thw[:2*count], targets)
    return action, geom, sem, features.backbone_features
