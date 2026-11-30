"""Instruction sampler for Level 1 / 2 / 3 (pure python). The bank is assets/prompts/instructions_v1.json:
sentence templates x target phrases x number forms, in English ("en") and Traditional Chinese ("zh"), each split
into "train" and "heldout" wordings. Sampling is driven by a numpy Generator so a dataset can be regenerated.

    sampler = InstructionSampler()
    ins = sampler.sample(task, rng)            # {"text": ..., "canonical": ..., "template": ..., "lang": ...}
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BANK = os.path.join(HERE, "assets", "prompts", "instructions_v1.json")
CANON_TARGET = {"colour": "the {c} die", "number": "the die showing {n}", "colour_number": "the {c} die showing {n}"}


class InstructionSampler:
    def __init__(self, path: str = BANK):
        with open(path, encoding="utf-8") as f:
            self.bank = json.load(f)
        self.version = self.bank["version"]

    def canonical(self, task) -> str:
        """fixed English wording, one per (level, target description, goal): the label to group paraphrases by."""
        t = CANON_TARGET[task.refer_by].format(c=task.colour, n=task.start_top)
        return self.bank["canonical"][str(task.level)].format(t=t, g=task.goal_face, f=getattr(task, "goal_front", None))

    def sample(self, task, rng, lang: str = "en", split: str = "train") -> dict:
        L = self.bank[lang]
        tgt = L["target"][task.refer_by][split]
        sen = L[str(task.level)][split]
        ti, si = int(rng.integers(len(tgt))), int(rng.integers(len(sen)))
        c = L["colours"][task.colour]
        c = c[int(rng.integers(len(c)))]
        n = L["numbers"][str(task.start_top)]
        n = n[int(rng.integers(len(n)))]
        g = f = ""
        if task.goal_face is not None:
            g = L["numbers"][str(task.goal_face)]
            g = g[int(rng.integers(len(g)))]
        if getattr(task, "goal_front", None) is not None:
            f = L["numbers"][str(task.goal_front)]
            f = f[int(rng.integers(len(f)))]
        text = sen[si].format(t=tgt[ti].format(c=c, n=n), g=g, f=f)
        text = text[0].upper() + text[1:]
        return {"text": text, "canonical": self.canonical(task), "lang": lang, "split": split,
                "template": f"{lang}/{task.level}/{split}/{si}", "target_phrase": f"{lang}/{task.refer_by}/{split}/{ti}",
                "bank": self.version}

    def subtask(self, name: str, task, **kw) -> str:
        params = {"t": CANON_TARGET[task.refer_by].format(c=task.colour, n=task.start_top), "g": task.goal_face,
                  "f": getattr(task, "goal_front", None)}
        params.update(kw)
        return self.bank["subtasks"][name].format(**params)

    def count(self, level: int, refer_by: str, lang: str = "en", split: str = "train") -> int:
        """number of distinct (sentence, target phrase) pairs, not counting digit / word number forms."""
        L = self.bank[lang]
        return len(L[str(level)][split]) * len(L["target"][refer_by][split])
