"""Show random list programs to a language model as worked examples and record what it answers. usage: collect_tasks.py GROUP OUT_DIR COUNT

Each task: 12 worked examples of a random one- or two-step program, then 8 new digits; the model writes 8 digits, always the likeliest digit.
A task is kept if the model is confident (probability over .5) on at least 80% of its answers and no digit makes up over 70% of them.
All tasks of a group share their inputs. GROUP 0 is development, 1 the test; they share no program's behaviour.
taskNN.npz: x, answer, confidence, states (internal states on the first PROBE sequences, see `leftover`). tasks.json: programs and what was rejected.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))
import generate_programs as g
from recover_long_programs import basis

MODEL, REVISION = "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"
SHOTS, SEQUENCES, TRIED, PROBE, BATCH, LAYERS, KEPT, N, V = 12, 2400, 160, 192, 96, range(4, 29, 4), 48, 8, 10


def leftover(x, h):
    """States [case, width] without what the own token and place explain: the KEPT strongest directions, scaled to total size 1."""
    place = torch.arange(N, device=h.device).repeat(len(x))
    hot = torch.nn.functional.one_hot(place * V + x.flatten().long(), N * V).float()
    plain = basis(torch.cat([hot, torch.nn.functional.one_hot(place, N).float()], 1))
    h = h.float()
    h = h - plain @ (plain.T @ h)
    size, axes = torch.linalg.eigh((h.T @ h).double())
    h = (h.double() @ axes[:, -KEPT:]).float()
    return h / h.pow(2).sum().sqrt()


class Answerer:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).cuda().eval()
        self.digits = torch.tensor([self.tok.encode(str(d))[0] for d in range(V)]).cuda()
        self.comma, = self.tok.encode(",")

    def ask(self, examples, x, states=False):
        """Answers and confidence [n, place]; with states also [part][n * place, width]: at the input digits, then where each answer is written."""
        text = lambda a: ",".join(map(str, a))
        before = "".join(f"{text(a)} -> {text(b)}\n" for a, b in examples)
        head = self.tok.encode(before)
        ids = torch.tensor([self.tok.encode(before + text(q) + " -> ")[len(head):] for q in x]).cuda()
        assert (ids[:, 0:2 * N:2] == self.digits[torch.as_tensor(x).cuda().long()]).all()
        answers, sure, parts = [], [], []
        with torch.no_grad():
            for b in ids.split(BATCH):
                past = self.model(torch.tensor([head]).cuda(), use_cache=True, logits_to_keep=1).past_key_values
                past.batch_repeat_interleave(len(b))
                now, a, c, seen = b, [], [], []
                for _ in range(N):
                    r = self.model(now, past_key_values=past, use_cache=True, logits_to_keep=1, output_hidden_states=states)
                    p = r.logits[:, -1].float().softmax(-1)[:, self.digits]
                    c.append(p.amax(1))
                    a.append(p.argmax(1))
                    if states:
                        seen.append([r.hidden_states[k] for k in LAYERS])
                    now = torch.stack([self.digits[a[-1]], torch.full_like(a[-1], self.comma)], 1)
                answers.append(torch.stack(a, 1))
                sure.append(torch.stack(c, 1))
                if states:
                    parts.append([h[:, 0:2 * N:2].flatten(0, 1) for h in seen[0]] + [torch.stack([s[k][:, -1] for s in seen], 1).flatten(0, 1) for k in range(len(LAYERS))])
        out = torch.cat(answers).cpu().numpy().astype(np.int8), torch.cat(sure).cpu().numpy()
        return out + ([torch.cat(p) for p in zip(*parts)],) if states else out


def main():
    group, out, count = int(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    assert group in (0, 1)
    out.mkdir(parents=True, exist_ok=True)
    used, host, kept, tried = set(), Answerer(), [], []
    for r in range(group + 1):
        rng = np.random.default_rng([20261223, r])
        x, shown = rng.integers(0, V, (SEQUENCES, N)).astype(np.int8), rng.integers(0, V, (SHOTS, N))
        for i in range(240 if r == group else 80):                          # development used under 80 draws; one-step programs run out near 320
            if len(kept) == count:
                break
            p = g.draw_program(1 + i % 2, rng, used)
            if r < group:
                continue
            begun, examples = time.time(), list(zip(shown.tolist(), g.execute(p, shown).tolist()))
            first, sure = host.ask(examples, x[:TRIED])
            confident, common = float((sure > .5).mean()), float(np.bincount(first.ravel(), minlength=V).max() / first.size)
            tried.append({"program": p, "confident": confident, "commonest": common, "right": float((first == g.execute(p, x[:TRIED])).mean())})
            if confident < .8 or common > .7:
                continue
            _, _, parts = host.ask(examples, x[:PROBE], states=True)
            answer, sure = host.ask(examples, x)
            states = torch.cat([leftover(torch.tensor(x[:PROBE]).cuda(), h) for h in parts], 1).half().cpu().numpy()
            np.savez_compressed(out / f"task{len(kept):02d}.npz", x=x, answer=answer, confidence=sure.astype(np.float16), states=states)
            kept.append(tried[-1])
            print(len(kept), f"{time.time() - begun:.0f}s confident {confident:.2f} commonest {common:.2f} right {tried[-1]['right']:.2f}", p, flush=True)
    assert len(kept) == count, "too few tasks passed"
    (out / "tasks.json").write_text(json.dumps({"kept": kept, "tried": tried}, default=int) + "\n")


if __name__ == "__main__":
    main()
