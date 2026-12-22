"""Host table and random split for the larger-vocabulary study: vocabulary and shape only, never a program.

usage: make_host_table.py CASES_DIR CONFIGS_DIR OUT.json      (InterpBench case files and ll_model_cfg.pkl files, which are not unpickled)
"""
import json
from pathlib import Path
import pickletools
import random
import re
import string
import sys


def words(seed=42, min_chars=1, max_chars=8, min_words=5, max_words=20):
    """Copy of InterpBench's get_words_vocab, with a private generator (same sequence)."""
    r, vocab = random.Random(seed), set()
    for _ in range(r.randint(min_words, max_words)):
        vocab.add("".join(r.choice(string.ascii_letters) for _ in range(r.randint(min_chars, max_chars))))
    return vocab


def vocabulary(text):
    m = re.fullmatch(r"vocabs\.get_(\w+)_vocab\((.*?)\)(?:\.union\((\{.*\})\))?", text)
    if not m:
        return None
    kw = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", m[2])}
    lo, hi = kw.get("min", 0), kw.get("max")
    if m[1] == "int_numbers":
        return list(range(lo, 11 if hi is None else hi))
    if m[1] == "float_numbers":
        hi = 5 if hi is None else hi
        return [lo + x * (hi - lo) / 20 for x in range(20)]
    if m[1] == "str_numbers":
        return sorted(map(str, range(lo, hi)))
    if m[1] == "words":
        return sorted(words(**kw) | set(re.findall(r'"(\w+)"', m[3] or "")))
    return None


def config(path):
    ops, out = [(o.name, a) for o, a, _ in pickletools.genops(path.read_bytes())], {}
    for i, (_, a) in enumerate(ops):
        if a in ("d_vocab", "d_vocab_out", "n_ctx", "attention_dir"):
            out[a] = next(b for n, b in ops[i + 1:i + 4] if "MEMO" not in n and "PUT" not in n)
    return out


def main():
    cases, configs, out = map(Path, sys.argv[1:])
    hosts, skipped = {}, []
    for f in sorted(configs.glob("*.pkl"), key=lambda p: int(p.stem)):
        c = config(f)
        body = re.search(r"def get_vocab.*?\n((?:.*\n)*?)(?=\n  def|\Z)", (cases / f"case_{f.stem}.py").read_text())
        vocab = vocabulary(re.search(r"return (.*)", body[1])[1])
        if c["d_vocab_out"] == 1 or c["d_vocab"] < 10 or f.stem in ("2", "3", "11"):      # one output, small, or already known here
            continue
        if vocab is None or len(vocab) + 2 != c["d_vocab"]:
            skipped.append(f.stem)
            continue
        text = isinstance(vocab[0], str)
        order = sorted([*vocab, "BOS", "PAD"]) if text else [*vocab, "BOS", "PAD"]
        hosts[f.stem] = {"symbols": len(vocab), "length": c["n_ctx"] - 1, "causal": c["attention_dir"] == "causal", "outputs": c["d_vocab_out"],
                         "bos": order.index("BOS"), "ids": [order.index(v) for v in vocab], "ordered": not text}
    rng = random.Random(20261221)
    split = {"development": [], "test": [], "reserve": []}
    for causal, dev, test in ((False, 5, 99), (True, 6, 14)):
        names = [k for k, h in hosts.items() if h["causal"] == causal]
        rng.shuffle(names)
        split["development"] += names[:dev]
        split["test"] += names[dev:dev + test]
        split["reserve"] += names[dev + test:]
    out.write_text(json.dumps({"split": split, "skipped": skipped, "hosts": hosts}, indent=1) + "\n")
    print({k: (len(v), v) for k, v in split.items()}, "skipped", skipped)


if __name__ == "__main__":
    main()
