"""Qwen3-VL (default Qwen/Qwen3-VL-4B-Instruct) via transformers, bf16, greedy decoding, with per-call timing.

Adapted from old/src/perception/qwen3vl.py (whiteboard work): bbox_2d comes back in a 0-1000 grid relative to the
image (verified there on known boxes), to_px() converts. Timing per call (wall clock, CUDA-synchronised):
  t_pre    : chat template + image preprocessing + host->GPU copy
  t_first  : generate() start -> first new token (prefill + 1 decode step)
  t_decode : first -> last token;  n_in / n_out tokens;  t_total = t_pre + t_first + t_decode
"""
from __future__ import annotations

import json
import re
import time

import numpy as np

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"


def strip_fence(t):
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    return m.group(1) if m else t


def parse_json(text):
    """Best-effort JSON from a model answer (code fences, trailing text, truncated list). Python object or None."""
    t = strip_fence(text).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for pat in (r"\[.*\]", r"\{.*\}"):
        m = re.search(pat, t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", t):  # salvage objects one by one (truncated list)
        try:
            objs.append(json.loads(m.group(0)))
        except Exception:
            pass
    return objs or None


def to_px(b, w, h):
    if b is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in b)
    x0, x1, y0, y1 = x0 * w / 1000, x1 * w / 1000, y0 * h / 1000, y1 * h / 1000
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def bbox_of(o):
    if not isinstance(o, dict):
        return None
    b = o.get("bbox_2d", o.get("bbox"))
    if isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
        return [float(v) for v in b]
    return None


class _Clock:
    """StoppingCriteria that only records when each new token arrives."""

    def __init__(self, torch):
        self.torch = torch
        self.t = []

    def __call__(self, input_ids, scores, **kw):
        self.torch.cuda.synchronize()
        self.t.append(time.perf_counter())
        return self.torch.zeros(input_ids.shape[0], dtype=self.torch.bool, device=input_ids.device)


class Qwen3VL:
    def __init__(self, device="cuda", model_id=MODEL_ID, dtype="bfloat16", attn="sdpa"):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.model_id = model_id
        t0 = time.perf_counter()
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=getattr(torch, dtype), device_map=device, attn_implementation=attn).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.load_s = time.perf_counter() - t0
        self.last = {}

    def chat(self, images, prompt, max_new_tokens=512):
        """images: list of HxWx3 uint8 arrays or PIL images (in order), then the text prompt. Returns the answer."""
        return self.chat_batch([images], [prompt], max_new_tokens)[0]

    def chat_batch(self, images_list, prompts, max_new_tokens=512):
        """several (images, prompt) conversations in one left-padded greedy generate(). self.last holds the timing of
        the whole call; n_out_each the answer length per element."""
        from PIL import Image
        from transformers import StoppingCriteriaList

        torch = self.torch
        convs = []
        for images, prompt in zip(images_list, prompts):
            pils = [Image.fromarray(np.asarray(i)) if not isinstance(i, Image.Image) else i for i in images]
            convs.append([{"role": "user", "content": [{"type": "image", "image": p} for p in pils] + [{"type": "text", "text": prompt}]}])
        self.processor.tokenizer.padding_side = "left"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inp = self.processor.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                 return_tensors="pt", padding=True).to(self.model.device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        clock = _Clock(torch)
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                      top_k=None, stopping_criteria=StoppingCriteriaList([clock]))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        gen = out[:, inp["input_ids"].shape[1]:]
        txt = self.processor.batch_decode(gen, skip_special_tokens=True)
        pad = self.processor.tokenizer.pad_token_id
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        n_each = []
        for row in gen.tolist():
            n = 0
            for t in row:
                n += 1
                if t in eos or t == pad:
                    break
            n_each.append(n)
        first = clock.t[0] if clock.t else t2
        grid = inp.get("image_grid_thw")
        self.last = {"t_pre": round(t1 - t0, 4), "t_first": round(first - t1, 4), "t_decode": round(t2 - first, 4),
                     "t_total": round(t2 - t0, 4), "n_in": int(inp["attention_mask"][0].sum()), "n_out": int(gen.shape[1]),
                     "n_out_each": n_each, "batch": len(prompts), "grid_thw": grid.tolist() if grid is not None else None}
        return txt
