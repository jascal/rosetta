"""Recover whole functions: recover_lists.py plus the longer list edits, repairs and dependent steps of list_programs.py.

usage: recover_list_programs.py OUT.json HOST.npz...        (torch; GPU used if present)
"""
from itertools import chain

import torch

import compose_program as old
import expressions as ex
import list_edits as le
import list_programs as programs
import recover_lists as lists
from recover_shortlisted import internal_order, sample


def unlisted(s, extra=(), memo=None):
    yield from lists.unlisted(s)
    yield from longer(s, extra, memo)


def longer(s, extra=(), memo=None):
    for t, f in programs.streams(s, extra, memo):
        g = lambda i, f=f: ("expression", f(i))
        g.last_only = getattr(f, "last_only", False)
        yield t, g


def after_edit(edit, left, x):
    """Every step on the result of an edit: (streams, naming function of the whole expression, how many elements are left [n, 1])."""
    s, seen = ex.apply(edit, x), {}
    extra = [("outer", q) for q in [left or ex.const(old.N), ex.LAST, ex.FIRST, ex.TOPS[0]]]
    count = ex.evaluate(left, x, seen)[:, :1] if left else torch.full_like(x[:, :1], old.N)
    listed = (old.steps(s[None])[0], lambda i: ("step", old.STEPS[i]))
    for t, name in chain([listed], unlisted(s, extra, {"outer": (x, seen)})):
        yield t, lambda i, name=name: ("then", edit, le.as_expression(name(i))), count


def cut(e, left):
    return ("if", ex.b2("<", ex.PLACE, left), e, ex.const(0))


def search_after_edits(x, y, best, some, host):
    """An edit, then one step that still sees the list before it; places behind the last remaining element may be set to 0."""
    xm, ym = x[some], y[some]
    probe = torch.cat([some, torch.arange(192, device=old.D)])
    encoded = torch.stack([ex.apply(e, x[probe]) for e, _ in programs.EDITS])
    few, yf = slice(0, old.FEW), ym[:old.FEW]
    for i in internal_order(host, x[probe], encoded):
        edit, left = programs.EDITS[i]
        for part, target in ((few, yf), (slice(None), ym)):                 # crowded ties on 12 sequences are settled on all 64
            found, close = [], 0
            for t, name, count in after_edit(edit, left, xm[part]):
                behind = programs.P >= count
                wrong = t != target
                ways = [(wrong.flatten(1).sum(1), False)]
                if left and not (target[behind] != 0).any():
                    ways.append(((wrong & ~behind).flatten(1).sum(1), True))
                for misses, short in ways:
                    close += int((misses <= 1).sum())
                    value, k = misses.topk(min(12, len(misses)), largest=False)
                    found += [(v, name, j, short) for v, j in zip(value.tolist(), k.tolist()) if v <= 1]
            if close <= 12:
                break
        found.sort(key=lambda f: (f[0], f[3]))
        for _, name, j, short in found[:16]:
            e = name(j)
            best.offer([("expression", cut(e, left) if short else e)])
        if best.done:
            return


def learn(x, y, host):
    first, agree = old.search(x, y)
    best = lists.Best(x, y, first, agree)
    if best.done:
        return first, agree, True, None
    some, tried = sample(x, y), None
    lists.search_rich_first(x, y, best, some, unlisted, programs.Repairs(x[some[:32]], y[some[:32]]))
    if not best.done:
        torch.cuda.empty_cache()
        search_after_edits(x, y, best, some, host)
    if not best.done:
        torch.cuda.empty_cache()
        tried = lists.search_rich_last(x, y, best, some, host, unlisted)
    best.simplify()
    return best.chain, best.agree, False, tried


if __name__ == "__main__":
    lists.main(learn)
