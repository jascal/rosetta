"""Give every test model and control its own folder with its own weights, so that both are searched the same way.

usage: split_weights.py ROUND RUN_DIR      Controls are rebuilt from the training seed and checked against their stored answers.
"""
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import train_program_hosts as t

number, run = int(sys.argv[1]), Path(sys.argv[2])
trained = torch.load(run / "weights.pt", weights_only=True)
count = len(trained["tok"])
g = torch.Generator("cuda").manual_seed(2 * 1000 + 950 + number)
t.init(count, g)
blank = {k: v.detach() for k, v in t.init(count, g).items()}
z = [np.load(run / f"control{i:02d}.npz") for i in range(count)]
got, _ = t.answers(blank, z[0]["x"][:2000].astype(np.int64))
assert (got == np.stack([q["answer"][:2000] for q in z])).mean() > .9999, "controls not reproduced"
for name, w in (("host", trained), ("control", {k: v.half().cpu() for k, v in blank.items()})):
    for i in range(count):
        folder = run / "each" / f"{name}{i:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({k: v[i:i + 1].clone() for k, v in w.items()}, folder / "weights.pt")
        if not (folder / "host0.npz").exists():
            os.link(run / f"{name}{i:02d}.npz", folder / "host0.npz")
print("split", 2 * count)
