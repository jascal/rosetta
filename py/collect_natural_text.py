"""Build-time references: pythia-160m float32 greedy next tokens on 128-token wikitext-103 windows.

Windows never cross an article. Training text is taken in order from the start; validation and test are used whole.
Resumable: finished blocks are kept in OUT_DIR. The test split needs --frozen, the committed freeze file.

usage: collect_natural_text.py {train|validation|test} OUT_DIR [--windows N] [--frozen FILE]      (GPU)
"""
import argparse
from pathlib import Path
import re

import numpy as np

LENGTH, BLOCK = 128, 6400
HEADING = re.compile(r"^ = [^=].*[^=] = \n?$")


def windows(split, limit):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    rows, article, current, number = [], [], [], -1

    def flush():
        ids = tok("".join(current))["input_ids"] if current else []
        for i in range(0, len(ids) - LENGTH + 1, LENGTH):
            rows.append(ids[i:i + LENGTH])
            article.append(number)

    for start in range(0, len(lines), 10_000):
        for text in lines[start:start + 10_000]["text"]:
            if HEADING.match(text):
                flush()
                current, number = [], number + 1
                if limit and len(rows) >= limit:
                    return np.array(rows[:limit], np.int32), np.array(article[:limit], np.int32)
            current.append(text)
    flush()
    return np.array(rows[:limit or None], np.int32), np.array(article[:limit or None], np.int32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "validation", "test"))
    p.add_argument("out", type=Path)
    p.add_argument("--windows", type=int, default=0)
    p.add_argument("--frozen", type=Path)
    a = p.parse_args()
    if a.split == "test" and not (a.frozen and a.frozen.exists()):
        p.error("the test split needs the committed freeze file")
    import torch
    from transformers import AutoModelForCausalLM
    a.out.mkdir(parents=True, exist_ok=True)
    cached = a.out / f"{a.split}_tokens.npz"
    if not cached.exists():
        x, article = windows(a.split, a.windows)
        np.savez(cached, x=x, article=article)
    x = np.load(cached)["x"]
    print(a.split, "windows", len(x), "contexts", x.size, flush=True)
    model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m", dtype=torch.float32).cuda().eval()
    for b in range(0, len(x), BLOCK):
        path = a.out / f"{a.split}_{b:07d}.npy"
        if path.exists():
            continue
        parts = []
        with torch.no_grad():
            for i in range(b, min(b + BLOCK, len(x)), 64):
                parts.append(model(torch.from_numpy(x[i:i + 64]).long().cuda()).logits.argmax(-1).cpu().numpy())
        np.save(path, np.concatenate(parts).astype(np.int32))
        print("done", min(b + BLOCK, len(x)), flush=True)


if __name__ == "__main__":
    main()
