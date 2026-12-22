"""Train one small transformer per generated program, all at once on the GPU. FROZEN: see docs/generated-programs-levels.md.

usage: train_program_hosts.py LEVEL GROUP OUT_DIR [COUNT [STEPS]]
Writes OUT_DIR/hostNN.npz (inputs from the training distribution and the host's answers; unusual inputs separately), controlNN.npz (the
same network with untrained random weights) and hosts.json (held-out accuracy). Host files hold no program: programs.json does.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from generate_programs import LENGTH, SYMBOLS, execute, inputs, programs

LAYERS, WIDTH, HEADS, BATCH, STEPS, POOL, JUDGED, UNUSUAL = 4, 128, 4, 256, 4_000, 1_000_000, 24_000, 6_000


def init(m, g):
    r = lambda *shape, scale: (torch.randn(m, *shape, generator=g, device="cuda") * scale).requires_grad_()
    w = {"tok": r(SYMBOLS, WIDTH, scale=.5), "pos": r(LENGTH, WIDTH, scale=.5), "out": r(WIDTH, SYMBOLS, scale=WIDTH ** -.5)}
    for i in range(LAYERS):
        w |= {f"qkv{i}": r(WIDTH, 3 * WIDTH, scale=WIDTH ** -.5), f"o{i}": r(WIDTH, WIDTH, scale=(2 * LAYERS * WIDTH) ** -.5),
              f"up{i}": r(WIDTH, 4 * WIDTH, scale=WIDTH ** -.5), f"bias{i}": r(1, 4 * WIDTH, scale=.1), f"down{i}": r(4 * WIDTH, WIDTH, scale=(8 * LAYERS * WIDTH) ** -.5)}
    return w


def norm(h):
    return F.layer_norm(h, (WIDTH,))


def forward(w, x):
    """x [batch, length] -> logits [model, batch, length, symbols]; attention looks both ways."""
    m, (b, n) = len(w["tok"]), x.shape
    h = (w["tok"][:, x] + w["pos"][:, None]).reshape(m, b * n, WIDTH)
    for i in range(LAYERS):
        q, k, v = (norm(h) @ w[f"qkv{i}"]).reshape(m * b, n, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        pattern = torch.softmax(q @ k.transpose(-1, -2) * (WIDTH // HEADS) ** -.5, -1)      # faster than the fused kernels at this length
        h = h + (pattern @ v).transpose(1, 2).reshape(m, b * n, WIDTH) @ w[f"o{i}"]
        h = h + F.gelu(norm(h) @ w[f"up{i}"] + w[f"bias{i}"]) @ w[f"down{i}"]
    return (norm(h) @ w["out"]).reshape(m, b, n, SYMBOLS)


def answers(w, x):
    with torch.no_grad():
        out = [forward(w, b).softmax(-1).max(-1) for b in torch.from_numpy(x).cuda().split(2000)]
    return torch.cat([o.indices for o in out], 1).cpu().numpy().astype(np.int8), torch.cat([o.values for o in out], 1).cpu().numpy()


def unusual(count, rng):
    """Sorted up, sorted down, palindromes, and one or two symbols."""
    x = rng.integers(0, SYMBOLS, (count, LENGTH))
    a, b, c = count // 4, count // 2, 3 * count // 4
    x[:a] = np.sort(x[:a], 1)
    x[a:b] = np.sort(x[a:b], 1)[:, ::-1]
    x[b:c, LENGTH // 2:] = x[b:c, :LENGTH // 2][:, ::-1]
    two = rng.integers(0, SYMBOLS, (count - c, 2))
    x[c:] = np.take_along_axis(two, rng.integers(0, 2, (count - c, LENGTH)), 1)
    return x


def main():
    level, group, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    ps = programs(level, group, int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6)
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else STEPS
    out.mkdir(parents=True, exist_ok=True)
    seed = level * 1000 + group
    rng = np.random.default_rng([7, seed])
    x = inputs(POOL, rng)
    y = torch.from_numpy(np.stack([np.concatenate([execute(p, c) for c in np.array_split(x, 20)]) for p in ps]).astype(np.int8)).cuda()
    pool = torch.from_numpy(x.astype(np.int8)).cuda()
    g = torch.Generator("cuda").manual_seed(seed)
    w, blank = init(len(ps), g), init(len(ps), g)
    opt = torch.optim.AdamW(w.values(), lr=1e-3, weight_decay=.01, fused=True)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / 300) * (1 - t / steps) + 1e-3)
    for t in range(steps):
        i = torch.randint(POOL, (BATCH,), generator=g, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            logits = forward(w, pool[i].long())
        loss = F.cross_entropy(logits.float().reshape(-1, SYMBOLS), y[:, i].long().reshape(-1), reduction="none").reshape(len(ps), -1).mean(1)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()                                              # models are independent; clip each one by itself
        size = torch.sqrt(sum((p.grad.reshape(len(ps), -1) ** 2).sum(1) for p in w.values()))
        for p in w.values():
            p.grad.mul_((1 / size.clamp_min(1)).reshape(-1, *[1] * (p.dim() - 1)))
        opt.step()
        plan.step()
        if t % 1000 == 999:
            print(t + 1, " ".join(f"{v:.1e}" for v in loss.tolist()), flush=True)
    seen = np.unique(x @ 10 ** np.arange(LENGTH))
    fresh = np.unique(inputs(2 * JUDGED, rng), axis=0)
    fresh = rng.permutation(fresh[~np.isin(fresh @ 10 ** np.arange(LENGTH), seen)])[:JUDGED]      # never trained on
    odd = unusual(UNUSUAL, rng)
    result = {}
    for name, weights in (("host", w), ("control", blank)):
        (a, p), (oa, op) = answers(weights, fresh), answers(weights, odd)
        for i, program in enumerate(ps):
            np.savez_compressed(out / f"{name}{i:02d}.npz", x=fresh.astype(np.int8), answer=a[i], prob=p[i], odd_x=odd.astype(np.int8), odd_answer=oa[i], odd_prob=op[i])
            if name == "host":
                result[f"host{i:02d}"] = {"accuracy": float((a[i] == execute(program, fresh)).mean()), "unusual_accuracy": float((oa[i] == execute(program, odd)).mean())}
    torch.save({k: v.detach().half().cpu() for k, v in w.items()}, out / "weights.pt")
    (out / "hosts.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "programs.json").write_text(json.dumps(ps) + "\n")
    print(json.dumps({k: [round(v["accuracy"], 5), round(v["unusual_accuracy"], 4)] for k, v in result.items()}))


if __name__ == "__main__":
    main()
