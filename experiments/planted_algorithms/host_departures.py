"""How often five test hosts depart from their planted programs, by kind of input. Exploratory. usage: host_departures.py HOST_DIR"""
import sys

import numpy as np

D = sys.argv[1]
for case, name in ((44, "number larger"), (63, "number smaller"), (97, "token / maximum"), (124, "all equal"), (110, "insert zeros")):
    z = np.load(f"{D}/case{case}.npz")
    x, a, sure = z["x"].astype(int), z["answer"].astype(int), z["prob"] >= .5
    n = x.shape[1]
    grid, other = x[:, :, None], x[:, None, :]
    top = np.broadcast_to(x.max(1, keepdims=True), x.shape)
    value = {44: (other > grid).sum(2), 63: (other < grid).sum(2), 97: np.where(top > 0, x / np.maximum(top, 1), 0).round(6),
             124: np.broadcast_to((x == x[:, :1]).all(1, keepdims=True), x.shape).astype(int),
             110: np.where(np.arange(n) % 2 == 0, x[:, np.arange(n) // 2], 0)}[case]
    _, v = np.unique(value, return_inverse=True)
    v = v.reshape(x.shape)
    distinct = np.array([len(set(r)) for r in x.tolist()])
    step = np.diff(x, axis=1)
    kind = np.where((step >= 0).all(1), "sorted up", np.where((step <= 0).all(1), "sorted down", np.where((x == x[:, ::-1]).all(1), "palindrome",
                    np.where(distinct <= 4, "4 symbols or fewer", "other"))))
    plain = kind == "other"
    table = np.zeros((v.max() + 1, a.max() + 1), int)               # value -> answer, read off ordinary inputs
    np.add.at(table, (v[plain][sure[plain]], a[plain][sure[plain]]), 1)
    if case == 124:                                                  # ordinary inputs are never all equal
        table[1] = 0
        table[1, 1] = 1
    wrong = (table.argmax(1)[v] != a) & sure
    print(case, name, {k: f"{wrong[kind == k].sum()}/{sure[kind == k].sum()} = {wrong[kind == k].sum() / sure[kind == k].sum():.3%}" for k in np.unique(kind)})
