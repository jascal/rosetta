"""Answers of an InterpBench host (small transformer with a planted algorithm) on its input space.

usage: collect_planted_host.py CASE WEIGHTS.pth OUT.npz      (torch; GPU used if present)
A negative CASE is a control: the same architecture with random weights (the file only gives the shapes).
Inputs are BOS then n symbols. All inputs are used when there are at most 20,000, otherwise a fixed random 20,000.
"""
import itertools
import sys

import numpy as np
import torch
import torch.nn.functional as F

# case: (symbols, sequence length without BOS, causal attention, BOS id, id of the first symbol)
# Ids follow the sorted vocabulary: digits sort before "BOS", letters and emoji after "PAD".
CASES = {7: (3, 9, False, 0, 2), 13: (3, 9, False, 3, 0), 14: (3, 9, False, 0, 2), 21: (3, 9, True, 0, 2), 24: (3, 9, True, 0, 2),
         15: (5, 4, True, 5, 0), 18: (5, 9, False, 0, 2), 19: (3, 14, True, 0, 2), 25: (3, 9, False, 0, 2), 26: (3, 9, True, 0, 2),
         36: (3, 9, True, 0, 2)}


def forward(w, ids, causal):
    x = w["embed.W_E"][ids] + w["pos_embed.W_pos"][:ids.shape[1]]
    for layer in range(1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))):
        a, m = f"blocks.{layer}.attn.", f"blocks.{layer}.mlp."
        q, k, v = (torch.einsum("btd,hde->bhte", x, w[a + "W_" + n]) + w[a + "b_" + n][None, :, None] for n in "QKV")
        s = q @ k.transpose(-1, -2) / q.shape[-1] ** .5
        if causal:
            s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool, device=s.device).triu(1), float("-inf"))
        x = x + torch.einsum("bhte,hed->btd", s.softmax(-1) @ v, w[a + "W_O"]) + w[a + "b_O"]
        x = x + F.gelu(x @ w[m + "W_in"] + w[m + "b_in"]) @ w[m + "W_out"] + w[m + "b_out"]
    return x @ w["unembed.W_U"] + w["unembed.b_U"]


def main():
    case, path, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    symbols, n, causal, bos, first = CASES[abs(case)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = {k: v.double() for k, v in torch.load(path, weights_only=True, map_location="cpu").items() if v.is_floating_point()}
    if case < 0:
        g = torch.Generator().manual_seed(-case)
        w = {k: torch.randn(v.shape, dtype=torch.float64, generator=g) for k, v in w.items()}
    w = {k: v.to(device) for k, v in w.items()}
    assert w["embed.W_E"].shape[0] == symbols + 2 and w["pos_embed.W_pos"].shape[0] == n + 1
    total = symbols ** n
    if total <= 20_000:
        x = np.array(list(itertools.product(range(symbols), repeat=n)), np.int8)
    else:
        codes = np.sort(np.random.default_rng(0).choice(total, 20_000, replace=False))
        x = np.stack([codes // symbols ** (n - 1 - i) % symbols for i in range(n)], 1).astype(np.int8)
    ids = torch.cat([torch.full((len(x), 1), bos), torch.from_numpy(x.astype(np.int64)) + first], 1).to(device)
    answer, prob = [], []
    with torch.no_grad():
        for i in range(0, len(ids), 2000):
            p, a = forward(w, ids[i:i + 2000], causal)[:, 1:].softmax(-1).max(-1)
            answer.append(a.cpu().numpy())
            prob.append(p.cpu().numpy())
    np.savez_compressed(out, x=x, answer=np.concatenate(answer).astype(np.int16), prob=np.concatenate(prob).astype(np.float32),
                        symbols=symbols, all_inputs=total <= 20_000)


if __name__ == "__main__":
    main()
