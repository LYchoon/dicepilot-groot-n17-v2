"""One conditioned policy for all three skills (2026-11-22, docs/Unified_Skill_Policy_Plan_v0.1.md): the shared
13-number state with filler, and the 32-number condition (B1 = CLIP text of the skill command, B2 = Qwen3-VL-8B
latent of the side image at the hand-over + the command). Used by the dataset builder, scripts/data/skill_conditions.py,
the policy server (dicepilot.policy.zmq_policy --condition) and the evaluation (eval_skill.py --unified).

State (13): the 6 joints, then
  target_x, target_y   the target die's position at the hand-over (m, robot frame)          all skills
  yaw                  yaw_of_die / 45 at the hand-over (in [-1, 1))                         all skills
  place_x, place_y     pick-place: where to put the die; flip / rotate: filler
  turn                 rotate: +1 ccw / -1 cw; pick-place / flip: filler
  release_roll         rotate: the wrist roll the planned turn ends at (LeRobot units); else filler
Filler = one record drawn from the skill that uses the field (pools.json: the place xy of every pick-place segment,
the (turn, release roll) pair of every rotate segment), seeded by a string key (segment key at build time, scene id
at evaluation), so the numbers alone do not tell which skill to run.

Everything above the `torch` imports is pure numpy: the evaluation imports unified_extra inside the sim container.
"""
from __future__ import annotations

import json
import zlib

import numpy as np

UNIFIED_EXTRA = ("target_x", "target_y", "yaw", "place_x", "place_y", "turn", "release_roll")
COND_DIM = 32
VLM_LAYER = 18                     # of 36 decoder layers; hidden_states[18] = output of layer 18
VLM_PROMPT = "Robot skill command:\n{}"
CLIP_MODEL = "openai/clip-vit-base-patch16"
VLM_MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def load_pools(path: str) -> dict:
    p = json.load(open(path))
    return {"place_xy": np.asarray(p["place_xy"], np.float32), "turn_roll": np.asarray(p["turn_roll"], np.float32)}


def unified_extra(skill: str, xy, yaw45: float, pools: dict, key: str, place_xy=None, turn=None,
                  release_roll=None) -> np.ndarray:
    """The 7 numbers after the joints. Real values for the fields the skill uses, filler for the others."""
    rng = np.random.default_rng(zlib.crc32(("filler/" + key).encode()))
    i_pp = int(rng.integers(len(pools["place_xy"])))       # both drawn for every skill: same stream everywhere
    i_rot = int(rng.integers(len(pools["turn_roll"])))
    place = np.asarray(place_xy, np.float32) if skill == "pp" else pools["place_xy"][i_pp]
    tr = np.asarray([turn, release_roll], np.float32) if skill == "rot" else pools["turn_roll"][i_rot]
    return np.asarray([xy[0], xy[1], yaw45, place[0], place[1], tr[0], tr[1]], np.float32)


# ------------------------------------------------------------------------------------------------------------
# condition encoders (host venv: torch + transformers)
# ------------------------------------------------------------------------------------------------------------
class ClipText:
    """command text -> 512-d pooled CLIP text feature (projected, not normalised)."""

    def __init__(self, device="cuda"):
        import torch
        from transformers import CLIPModel, CLIPTokenizer
        self.torch = torch
        self.tok = CLIPTokenizer.from_pretrained(CLIP_MODEL)
        self.model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
        self.device = device

    def __call__(self, texts: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            t = self.tok(texts, padding=True, return_tensors="pt").to(self.device)
            f = self.model.get_text_features(**t)
            if not isinstance(f, self.torch.Tensor):           # transformers 5 may return an output object
                f = f.pooler_output if getattr(f, "pooler_output", None) is not None else f[0]
        return f.float().cpu().numpy()


class VlmLatent:
    """(side image RGB uint8, command text) -> 4096-d: Qwen3-VL-8B hidden state after layer VLM_LAYER, averaged over
    the command's tokens (the image comes first, so they attend to it). One pass per sub-task, never per frame."""

    def __init__(self, device="cuda", dtype="bfloat16"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(VLM_MODEL)
        self.model = AutoModelForImageTextToText.from_pretrained(VLM_MODEL, dtype=getattr(torch, dtype)).to(device).eval()
        self.device = device

    def span(self, ids: list[int], text: str) -> tuple[int, int]:
        sub = self.proc.tokenizer(text, add_special_tokens=False)["input_ids"]
        hits = [i for i in range(len(ids) - len(sub) + 1) if ids[i:i + len(sub)] == sub]
        if len(hits) != 1:
            raise RuntimeError(f"command tokens found {len(hits)} times in the prompt: {text!r}")
        return hits[0], hits[0] + len(sub)

    def __call__(self, image: np.ndarray, text: str) -> np.ndarray:
        from PIL import Image
        img = Image.fromarray(np.ascontiguousarray(image))
        msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": VLM_PROMPT.format(text)}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        inp = self.proc(text=[prompt], images=[img], return_tensors="pt").to(self.device)
        a, b = self.span(inp["input_ids"][0].tolist(), text)
        with self.torch.inference_mode():
            out = self.model(**inp, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states[VLM_LAYER][0, a:b]                      # (n_tokens, 4096)
        return hs.float().mean(0).cpu().numpy()


def fit_pca(X: np.ndarray, k: int = COND_DIM) -> dict:
    """whitened PCA: z = (x - mean) @ W, W = V_k / sqrt(var_k); every component of z has unit variance on X."""
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = S ** 2 / (len(X) - 1)
    W = Vt[:k].T / np.sqrt(var[:k])
    return {"mean": mu.astype(np.float64), "W": W.astype(np.float64), "var": var[:k], "var_total": float(var.sum())}


def apply_pca(pca: dict, X: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, np.float64) - pca["mean"]) @ pca["W"]).astype(np.float32)


class Conditioner:
    """Server side: (text, side image at the hand-over) -> the 32 numbers the policy was trained with.
    kind txt: CLIP in-process; kind vlm: the side image goes through the recorder's AV1 640 x 480 coding first, then
    to scripts/eval/vlm_condition_server.py over ZMQ (one VLM for all shards)."""

    def __init__(self, kind: str, cond_dir: str, device="cuda", vlm_host="127.0.0.1", vlm_port=None, token=None):
        assert kind in ("txt", "vlm"), kind
        z = np.load(f"{cond_dir}/pca_{kind}.npz")
        self.pca = {"mean": z["mean"], "W": z["W"]}
        self.kind = kind
        if kind == "txt":
            self.enc = ClipText(device)
        else:
            from dicepilot.policy.zmq_policy import PolicyClient
            assert vlm_port, "condition vlm needs --vlm_port"
            self.client = PolicyClient(vlm_host, int(vlm_port), token=token)

    def raw(self, text: str, side=None, coded: bool = False) -> np.ndarray:
        if self.kind == "txt":
            return self.enc([text])[0]
        img = np.asarray(side)
        if not coded:                                  # rendered frame -> what the recorder stored
            from dicepilot.policy.zmq_policy import FramePath
            img = FramePath._roundtrip(np.ascontiguousarray(img), "libsvtav1", {"g": "2", "crf": "30"})
        return np.asarray(self.client.call_endpoint("latent", {"image": img, "text": text})["latent"], np.float32)

    def __call__(self, text: str, side=None, coded: bool = False) -> np.ndarray:
        return apply_pca(self.pca, self.raw(text, side, coded)[None])[0]

    def with_clean_check(self, text: str, side) -> tuple[np.ndarray, dict]:
        """vlm, rendered frame: the condition (AV1 path) and how far the clean render's latent is from it (P3)."""
        r_av1, r_clean = self.raw(text, side, False), self.raw(text, side, True)
        z_av1, z_clean = apply_pca(self.pca, np.stack([r_av1, r_clean]))
        cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))  # noqa: E731
        return z_av1, {"cos_raw": round(cos(r_av1, r_clean), 5), "cos_cond": round(cos(z_av1, z_clean), 5),
                       "l2_cond": round(float(np.linalg.norm(z_av1 - z_clean)), 4)}
