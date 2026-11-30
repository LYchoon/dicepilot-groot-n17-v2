"""Thin wrapper around the official SAM 3 image model (facebookresearch/sam3).

Usage (venv: envs/vision, see envs/vision_ENV.md):

    import sys; sys.path.insert(0, "<repo>/src")
    from dicepilot.perception.sam3_wrapper import Sam3Segmenter   (copied from old/src/perception/, unchanged)

    seg = Sam3Segmenter("cuda")                       # loads sam3.pt from HF_HOME
    dets = seg.segment_text(img_rgb_uint8, "red word", score_thresh=0.5)
    for d in dets:
        d["mask"]      # bool[H, W]
        d["box_xyxy"]  # np.float32[4], pixels in the input image
        d["score"]     # float (detection prob * presence prob)

    one = seg.segment_box(img_rgb_uint8, [x0, y0, x1, y1])   # SAM1-style: mask of that object
    sim = seg.segment_exemplar(img_rgb_uint8, [[x0, y0, x1, y1]])  # all instances like the box

Importing this module has no side effects: torch / sam3 are imported and the
model is built only when Sam3Segmenter(...) is constructed.

Images: HxWx3 uint8 RGB numpy arrays (or PIL images). The image embedding is
cached, so calling several prompts on the same image only runs the backbone
once; pass `image=None` to reuse the last image explicitly.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

Detection = Dict[str, Any]  # {"mask": bool[H,W], "box_xyxy": float32[4], "score": float}

_HF_CKPTS = {
    "sam3": ("facebook/sam3", "sam3.pt"),
    # SAM 3.1 detector weights load into the image model (only an unused FPN
    # level is missing); text prompts verified, box mode not verified.
    "sam3.1": ("facebook/sam3.1", "sam3.1_multiplex.pt"),
}


def resolve_checkpoint(version: str = "sam3") -> str:
    """Path to the checkpoint in $HF_HOME; uses the local cache first so no
    token / network is needed once downloaded, else downloads (needs HF_TOKEN)."""
    from huggingface_hub import hf_hub_download

    repo_id, filename = _HF_CKPTS[version]
    try:
        return hf_hub_download(repo_id, filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id, filename)


def _as_pil(image):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got {arr.dtype}")
    return Image.fromarray(np.ascontiguousarray(arr), mode="RGB")


class Sam3Segmenter:
    """SAM 3 image segmenter with text, exemplar-box and single-box prompts.

    Args:
        device: "cuda", "cuda:0", ... or "cpu" (CPU is very slow).
        checkpoint_path: path to sam3.pt; None -> resolve_checkpoint(version)
            from $HF_HOME (downloads if missing; needs HF_TOKEN for the gated repo).
        version: "sam3" (default) or "sam3.1" when checkpoint_path is None.
        enable_box_mode: also build the SAM1-style interactive head needed by
            segment_box() (adds the tracker weights, ~+0.5 GB).
        bf16: run under torch.autocast(bfloat16), as the official notebooks do.
        default_score_thresh: threshold used when score_thresh is None.
    """

    def __init__(
        self,
        device: str = "cuda",
        checkpoint_path: Optional[str] = None,
        enable_box_mode: bool = True,
        bf16: bool = True,
        default_score_thresh: float = 0.5,
        resolution: int = 1008,
        version: str = "sam3",
    ) -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._torch = torch
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == "cuda"
        self.default_score_thresh = float(default_score_thresh)
        self.enable_box_mode = enable_box_mode

        # sam3 creates some cached tensors with a hard-coded device="cuda"
        # (= current CUDA device), so make the requested GPU current first.
        # Preferred: CUDA_VISIBLE_DEVICES=<gpu> and device="cuda".
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device.index)
        if checkpoint_path is None:
            checkpoint_path = resolve_checkpoint(version)
        self.checkpoint_path = checkpoint_path
        # sam3's builder only knows "cuda" / "cpu"; build on CPU then move.
        model = build_sam3_image_model(
            device="cpu",
            checkpoint_path=checkpoint_path,
            load_from_HF=False,
            enable_inst_interactivity=enable_box_mode,
            eval_mode=True,
        )
        self.model = model.to(self.device).eval()
        self.processor = Sam3Processor(
            self.model,
            resolution=resolution,
            device=str(self.device),
            confidence_threshold=self.default_score_thresh,
        )
        self._state: Optional[Dict[str, Any]] = None
        self._hw: Optional[tuple] = None

    # ------------------------------------------------------------------ utils
    def _ctx(self):
        torch = self._torch
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode())
        if self.bf16:
            stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
        return stack

    def set_image(self, image) -> None:
        """Compute and cache the image embedding (backbone forward)."""
        pil = _as_pil(image)
        with self._ctx():
            self._state = self.processor.set_image(pil)
        self._hw = (pil.height, pil.width)

    def _prepare(self, image) -> Dict[str, Any]:
        if image is not None:
            self.set_image(image)
        if self._state is None:
            raise ValueError("no image set: pass an image or call set_image() first")
        self.processor.reset_all_prompts(self._state)
        return self._state

    @staticmethod
    def _xyxy_to_norm_cxcywh(box_xyxy: Sequence[float], h: int, w: int) -> List[float]:
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        return [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]

    def _collect(self, state: Dict[str, Any]) -> List[Detection]:
        masks = state["masks"].squeeze(1).cpu().numpy().astype(bool)  # N,H,W
        boxes = state["boxes"].float().cpu().numpy().astype(np.float32)  # N,4
        scores = state["scores"].float().cpu().numpy()
        order = np.argsort(-scores)
        return [
            {"mask": masks[i], "box_xyxy": boxes[i], "score": float(scores[i])}
            for i in order
        ]

    # ---------------------------------------------------------------- prompts
    def segment_text(
        self, image, prompt: str, score_thresh: Optional[float] = None
    ) -> List[Detection]:
        """All instances of a short noun-phrase concept, sorted by score."""
        state = self._prepare(image)
        self.processor.confidence_threshold = (
            self.default_score_thresh if score_thresh is None else float(score_thresh)
        )
        with self._ctx():
            state = self.processor.set_text_prompt(prompt=prompt, state=state)
        return self._collect(state)

    def segment_exemplar(
        self,
        image,
        boxes_xyxy: Sequence[Sequence[float]],
        labels: Optional[Sequence[bool]] = None,
        prompt: Optional[str] = None,
        score_thresh: Optional[float] = None,
    ) -> List[Detection]:
        """SAM 3 visual-exemplar prompt: find every instance similar to the
        positive box(es) (negatives exclude). Optional text prompt combines."""
        state = self._prepare(image)
        h, w = self._hw
        labels = [True] * len(boxes_xyxy) if labels is None else list(labels)
        self.processor.confidence_threshold = (
            self.default_score_thresh if score_thresh is None else float(score_thresh)
        )
        with self._ctx():
            if prompt is not None:
                text_out = self.model.backbone.forward_text([prompt], device=str(self.device))
                state["backbone_out"].update(text_out)
            for box, lab in zip(boxes_xyxy, labels):
                state = self.processor.add_geometric_prompt(
                    box=self._xyxy_to_norm_cxcywh(box, h, w), label=bool(lab), state=state
                )
        return self._collect(state)

    def segment_box(
        self, image, box_xyxy: Sequence[float], multimask: bool = False
    ) -> Detection:
        """SAM1-style interactive prompt: the mask of the single object inside
        the box (pixel xyxy). Returns the best-scoring mask."""
        if not self.enable_box_mode:
            raise RuntimeError("construct Sam3Segmenter(enable_box_mode=True) to use segment_box")
        state = self._prepare(image)
        with self._ctx():
            masks, scores, _ = self.model.predict_inst(
                state,
                point_coords=None,
                point_labels=None,
                box=np.asarray(box_xyxy, dtype=np.float32)[None, :],
                multimask_output=multimask,
            )
        masks = np.asarray(masks)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        best = int(np.argmax(scores))
        mask = masks.reshape(-1, *masks.shape[-2:])[best] > 0
        ys, xs = np.nonzero(mask)
        tight = (
            np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
            if xs.size
            else np.asarray(box_xyxy, np.float32)
        )
        return {"mask": mask, "box_xyxy": tight, "score": float(scores[best])}

    # ---------------------------------------------------------------- cleanup
    def close(self) -> None:
        """Drop the model and cached features and release GPU memory."""
        self._state = None
        self.processor = None
        self.model = None
        if self.device.type == "cuda":
            self._torch.cuda.empty_cache()
