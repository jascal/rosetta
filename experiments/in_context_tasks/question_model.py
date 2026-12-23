"""Ask the language model more about test tasks already used. usage: question_model.py more|reorder TASKS.json OUT_DIR

TASKS.json: the stored results.json. more: 8,000 new sequences for every fifth task (moreNN.npz). reorder: 200 of the unseen sequences of every task,
with the same worked examples in two other orders (reorder.npz).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

from collect_tasks import N, SEQUENCES, SHOTS, V, Answerer, g

what, out = sys.argv[1], Path(sys.argv[3])
kept = dict(json.loads(Path(sys.argv[2]).read_text())["tasks"])["kept"]
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng([20261223, 1])                                  # as in collect_tasks.py, group 1
x, shown = rng.integers(0, V, (SEQUENCES, N)).astype(np.int8), rng.integers(0, V, (SHOTS, N))
plain = lambda p: [tuple(q) for q in p]
host, new = Answerer(), np.random.default_rng([20261223, 7])
if what == "more":
    fresh = new.integers(0, V, (8_000, N)).astype(np.int8)
    for i in range(0, 60, 5):
        if (out / f"more{i:02d}.npz").exists():
            continue
        begun, p = time.time(), plain(kept[i]["program"])
        answer, sure = host.ask(list(zip(shown.tolist(), g.execute(p, shown).tolist())), fresh)
        np.savez_compressed(out / f"more{i:02d}.npz", x=fresh, answer=answer, confidence=sure.astype(np.float16))
        print(i, f"{time.time() - begun:.0f}s", flush=True)
else:
    orders = [new.permutation(SHOTS), new.permutation(SHOTS)]
    answers, stored = [], np.load(Path(sys.argv[2]).parent / "answers.npz")["answers"]
    for i in range(60):
        p = plain(kept[i]["program"])
        examples = list(zip(shown.tolist(), g.execute(p, shown).tolist()))
        answers.append([host.ask([examples[j] for j in o], x[1600:1800])[0] for o in orders])
        print(i, *(round(float((stored[i, 1600:1800] == a).mean()), 3) for a in answers[-1]), flush=True)
    np.savez_compressed(out / "reorder.npz", answers=np.array(answers), orders=np.array(orders))
