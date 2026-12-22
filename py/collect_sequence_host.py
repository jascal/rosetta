"""Answers of a larger-vocabulary InterpBench host on a fixed random mixture of sequences.

usage: collect_sequence_host.py HOSTS.json CASE WEIGHTS.pth OUT.npz [RANDOM_SEED]      (torch; GPU used if present)
With RANDOM_SEED the weights are replaced by random ones of the same shapes: a control.
Mixture: 40% uniform tokens; 30% drawn from 2 to 4 randomly chosen symbols; 10% each sorted up, sorted down and palindromic.
"""
import json
import sys

import numpy as np
import torch

from collect_planted_host import forward

SEQUENCES = 23_000


def sequences(symbols, n, rng):
    x = rng.integers(0, symbols, (SEQUENCES, n))
    kind = rng.random(SEQUENCES)
    few = np.flatnonzero((kind >= .4) & (kind < .7))
    for i in few:
        x[i] = rng.choice(rng.choice(symbols, rng.integers(2, 5), replace=False), n)
    up, down, pal = ((kind >= a) & (kind < a + .1) for a in (.7, .8, .9))
    x[up] = np.sort(x[up], 1)
    x[down] = np.sort(x[down], 1)[:, ::-1]
    x[pal, n - n // 2:] = x[pal, :n // 2][:, ::-1]
    x = np.unique(x, axis=0)
    return x[rng.permutation(len(x))]


def main():
    hosts, case, path, out = sys.argv[1:5]
    h = json.load(open(hosts))["hosts"][case]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = {k: v.double() for k, v in torch.load(path, weights_only=True, map_location="cpu").items() if v.is_floating_point()}
    if len(sys.argv) > 5:
        g = torch.Generator().manual_seed(int(sys.argv[5]))
        w = {k: torch.randn(v.shape, dtype=torch.float64, generator=g) for k, v in w.items()}
    w = {k: v.to(device) for k, v in w.items()}
    assert w["embed.W_E"].shape[0] == h["symbols"] + 2 and w["unembed.W_U"].shape[1] == h["outputs"]
    x = sequences(h["symbols"], h["length"], np.random.default_rng(0))
    ids = torch.from_numpy(np.concatenate([np.full((len(x), 1), h["bos"]), np.array(h["ids"])[x]], 1)).to(device)
    answer, prob = [], []
    with torch.no_grad():
        for i in range(0, len(ids), 2000):
            p, a = forward(w, ids[i:i + 2000], h["causal"])[:, 1:].softmax(-1).max(-1)
            answer.append(a.cpu().numpy())
            prob.append(p.cpu().numpy())
    np.savez_compressed(out, x=x.astype(np.int16), answer=np.concatenate(answer).astype(np.int16), prob=np.concatenate(prob).astype(np.float32),
                        symbols=h["symbols"], ordered=h["ordered"])


if __name__ == "__main__":
    main()
