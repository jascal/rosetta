"""How many confident mistakes do fresh number formats give? Prints counts only, never which wrong number was said.

usage: feasibility.py [MODEL] [SAMPLE_PER_FORMAT]      (GPU)
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = sys.argv[1] if len(sys.argv) > 1 else "EleutherAI/pythia-1.4b"
size = int(sys.argv[2]) if len(sys.argv) > 2 else 2400
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
FORMATS = {"semicolon": (" ", ";"), "and": (" ", " and"), "space": (" ", ""), "newline": ("", "\n"), "arrow": (" ", " ->")}
STEPS = [s for m in (2, 4, 6, 8, 10, 12, 16, 20) for s in (m, -m)]
rng = np.random.default_rng(1)
for label, (lead, sep) in FORMATS.items():
    number = [tok(f"{lead}{v}")["input_ids"] for v in range(1000)]
    top = next(i for i, t in enumerate(number) if len(t) > 1) - 1
    number = np.array([t[0] for t in number[:top + 1]])
    joint = tok(sep)["input_ids"] if sep else []
    every = [(k, s, a) for k in (4, 6, 8) for s in STEPS for a in range(top + 1) if 0 <= a + k * s <= top]
    pick = [every[i] for i in sorted(rng.choice(len(every), min(size, len(every)), replace=False))]
    sure, wrong, other = {}, {}, 0
    for k in (4, 6, 8):
        rows = [r for r in pick if r[0] == k]
        x = [[t for i in range(k) for t in [number[a + i * s], *joint]] for _, s, a in rows]
        assert tok("".join(f"{lead}{rows[0][2] + i * rows[0][1]}{sep}" for i in range(k)))["input_ids"] == x[0], label
        with torch.no_grad():
            for i in range(0, len(x), 128):
                p, a = model(torch.tensor(np.array(x[i:i + 128])).cuda(), logits_to_keep=1).logits[:, -1].softmax(-1).max(-1)
                for (_, s, st), q, t in zip(rows[i:i + 128], p.tolist(), a.tolist()):
                    if q < .5:
                        continue
                    if t not in number:
                        other += 1
                        continue
                    sure[abs(s)] = sure.get(abs(s), 0) + 1
                    wrong[abs(s)] = wrong.get(abs(s), 0) + (t != number[st + k * s])
    print(f"{label:10s} top {top} all {len(every)} sampled {len(pick)} confident {sum(sure.values())} not a number {other} "
          f"mistakes by |step| {dict(sorted(wrong.items()))}", flush=True)
