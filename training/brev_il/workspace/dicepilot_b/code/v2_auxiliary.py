"""Training-only heads for the current two-view GR00T observation."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPVisionModel
from vggt_omega.models import VGGTOmega


def resize(images, size):
    return F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)


class Teachers(nn.Module):
    def __init__(self, root):
        super().__init__()
        self.geometry = VGGTOmega()
        weights = torch.load(root / "omega/vggt_omega_1b_512.pt", map_location="cpu", weights_only=True)
        self.geometry.load_state_dict(weights)
        self.semantic = CLIPVisionModel.from_pretrained(root / "clip")
        self.register_buffer("mean", torch.tensor([0.48145466, 0.45782750, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, views):
        # Same post-crop uint8 frames passed to the native GR00T collator.
        if views.ndim != 5 or views.shape[1:3] != (2, 3) or views.dtype != torch.uint8:
            raise ValueError("Expected B x 2 x 3 x H x W uint8 images")
        b = len(views)
        rgb = views.flatten(0, 1).float() / 255
        h, w = rgb.shape[-2:]
        shape = tuple(max(16, round(d * 512 / max(h, w) / 16) * 16) for d in (h, w))
        geo = self.geometry(resize(rgb, shape).unflatten(0, (b, 2)))
        depth = geo["depth"].reshape(b, 2, *shape).float()
        conf = geo["depth_conf"].reshape_as(depth).float()
        valid = depth.isfinite() & (depth > 0) & conf.isfinite()
        threshold = torch.nanquantile(conf.masked_fill(~valid, torch.nan).flatten(2), .25, dim=2)
        valid &= conf >= threshold[:, :, None, None]
        log_depth = depth.masked_fill(~valid, 1).log()
        center = torch.nanmedian(log_depth.masked_fill(~valid, torch.nan).flatten(1), dim=1).values
        if not center.isfinite().all():
            raise ValueError("No valid teacher depth")
        depth_target = (log_depth - center[:, None, None, None]).masked_fill(~valid, 0)
        pixels = (resize(rgb, (224, 224)) - self.mean) / self.std
        patches = self.semantic(pixel_values=pixels).last_hidden_state[:, 1:].float()
        semantics = patches.transpose(1, 2).reshape(b, 2, -1, 14, 14)
        return depth_target, valid, semantics


class AuxiliaryHeads(nn.Module):
    def __init__(self, width, semantic_width=768):
        super().__init__()
        self.depth = nn.Linear(width, 1)
        self.semantic = nn.Linear(width, semantic_width)

    def forward(self, features, mask, grid, targets, merge=2):
        depth, valid, semantic = targets
        geometry_losses, semantic_losses = [], []
        for b in range(len(features)):
            tokens = features[b, mask[b]]
            offset = 0
            for v, (t, h, w) in enumerate(grid.reshape(len(features), 2, 3)[b].tolist()):
                if t != 1 or h % merge or w % merge:
                    raise ValueError("Unexpected merged image grid")
                size = (h // merge, w // merge)
                count = size[0] * size[1]
                x = tokens[offset:offset + count]
                offset += count
                weights = F.adaptive_avg_pool2d(valid[b:b+1, v:v+1].float(), size).flatten()
                truth = F.adaptive_avg_pool2d(depth[b:b+1, v:v+1], size).flatten() / weights.clamp_min(1e-6)
                geometry_losses.append(((self.depth(x).float().flatten() - truth).abs() * weights).sum() / weights.sum().clamp_min(1e-6))
                patches = F.adaptive_avg_pool2d(semantic[b, v], size).flatten(1).T
                semantic_losses.append((1 - F.cosine_similarity(self.semantic(x).float(), patches)).mean())
            if offset != len(tokens):
                raise ValueError("Image tokens do not match the side/wrist grids")
        return torch.stack(geometry_losses).mean(), torch.stack(semantic_losses).mean()


def unfreeze_backbone(policy):
    backbone = policy.backbone.model
    backbone.requires_grad_(False)
    for module in [*backbone.visual.blocks[-4:], backbone.visual.merger, *backbone.language_model.layers[-2:]]:
        module.requires_grad_(True)
