"""Follow-up, chosen after seeing the other checks: does a weighted vote predict the model's answers better than the short rule? usage: weighted_vote.py OUT.json

Fitted on the 1,600 learning sequences of each of the 60 tasks (10% of them decide when to stop), judged on the 800 the rules were judged on. The answer at
each place is the digit with the highest score.
place vote: a digit's own weight, plus a weight for every place it stands in (144 numbers). place and digit vote: the place weights differ by digit (720).
any digit for any: every digit at every place may speak for every answer (6,480).
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

D = "cuda" if torch.cuda.is_available() else "cpu"
STORE = Path(__file__).resolve().parents[2] / "reference/benchmarks/language_model_states"
z, R = np.load(STORE / "answers.npz"), json.loads((STORE / "results.json").read_text())["results"]["answers"]
x, y = torch.from_numpy(z["x"]).long().to(D), torch.from_numpy(z["answers"]).long().to(D)
T, hot = len(y), F.one_hot(x, 10).float()                                   # hot [sequence, read place, digit]
out = {"rule": [R[f"task{i:02d}"]["agreement"] for i in range(T)]}
for name, shape, form in (("place vote", (T, 8, 8), "tpj,njv->tnpv"), ("place and digit vote", (T, 8, 8, 10), "tpjv,njv->tnpv"), ("any digit for any", (T, 8, 8, 10, 10), "tpjcv,njc->tnpv")):
    w, own = (torch.zeros(s, device=D, requires_grad=True) for s in (shape, (T, 1, 8, 10)))
    opt, best, kept = torch.optim.Adam([w, own], .05), torch.full((T,), -1., device=D), torch.zeros(T, device=D)
    for k in range(400):
        loss = F.cross_entropy((torch.einsum(form, w, hot[:1440]) + own).flatten(0, 2), y[:, :1440].flatten(), reduction="sum") / (1440 * 8)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k % 10 == 9:
            with torch.no_grad():
                right = ((torch.einsum(form, w, hot[1440:]) + own).argmax(-1) == y[:, 1440:]).float()
                stop, test = right[:, :160].mean((1, 2)), right[:, 160:].mean((1, 2))
                kept, best = torch.where(stop > best, test, kept), torch.maximum(stop, best)
    out[name] = kept.tolist()
rule = np.array(out["rule"])
for k, v in out.items():
    print(k, f"{np.mean(v):.4f} better than the rule on {(np.array(v) > rule + .002).sum()}, worse on {(np.array(v) < rule - .002).sum()}")
Path(sys.argv[1]).write_text(json.dumps(out) + "\n")
