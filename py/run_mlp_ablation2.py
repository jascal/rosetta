"""Run D stage 2: the registered conditional, full-sequence ablation.

Stage 1 ablated each layer's whole MLP at the answer position. Stage 2 asks
whether the layers that matter also matter along the whole sequence -- at the
copy source, not only at the answer position.

The layer set is the preregistered rule, applied to stage 1's own summary:

    L2 = {layers whose sweep arm flipped at least one copy answer}
         ∪ {the single layer with the largest mean |dlogit| over copy rows}
         ∪ {7, 15, 23}

This driver imports stage 1 rather than modifying it: stage 1's sources are
hashed in its frozen manifest, and the archive must keep replaying byte for
byte. Everything here is a second, separately frozen boundary.
"""
import argparse
import json
from pathlib import Path
import time

from benchmark_induction import DL
from certificate import sha256

import run_mlp_ablation as stage1

ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ("plan.json", "interventions.jsonl", "frozen.json", "summary.json")


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def layer_set(out):
    """The preregistered rule, applied to stage 1's summary."""
    summary = read(out / "summary.json")
    relations = summary["relations"]
    layers = {int(row[0]) for row in relations["sweep_flip"]}
    # The single layer with the largest mean |dlogit|; ties go to the lower
    # layer index, so the choice is deterministic and never a judgement call.
    best = max((row for row in relations["mean_abs"] if row[0] == "sweep"),
               key=lambda row: (float(row[2]), -int(row[1])))
    layers.add(int(best[1]))
    layers.update(stage1.WRITEBACK)
    return sorted(layers), int(best[1])


def before_stage2(out):
    """Stage 1's freeze stands; stage 2 has its own boundary.

    The stage-2 plan may be built after stage 1 was frozen -- that is the
    registered conditional -- but never after a stage-2 intervention ran.
    """
    if (out / "frozen-stage2.json").exists():
        raise ValueError("stage 2 is already frozen")
    journal = out / "interventions.jsonl"
    if journal.exists():
        for line in journal.read_text().splitlines():
            if json.loads(line)["arm"] == "full":
                raise ValueError("stage-2 interventions already exist")


def plan(a):
    out = a.out
    stage1.input_gate(out)
    before_stage2(out)
    layers, best = layer_set(out)
    summary = read(out / "summary.json")["relations"]
    facts = stage1.arm_facts(out, stage2_layers=tuple(layers))
    facts["sweep_flip"] = "".join(f"{row[0]}\n" for row in summary["sweep_flip"])
    facts["sweep_mean"] = "".join(f"{row[1]}\t{row[2]}\n" for row in summary["mean_abs"]
                                  if row[0] == "sweep")
    facts["writeback"] = "".join(f"{l}\n" for l in stage1.WRITEBACK)
    facts.pop("sweep_arm", None)
    facts.pop("cumul_arm", None)
    facts.pop("cumul_member", None)
    facts.pop("ident_arm", None)
    facts.pop("donor_arm", None)
    result = stage1.checked(out, "plan-stage2", DL / "mlp_ablation_stage2_plan.dl",
                             DL / "mlp_ablation_stage2_plan.dl", facts)
    relations = result["relations"]
    entries = {}
    for (i, arm, key, layer, mode, allpos) in relations["plan"]:
        if arm != "full":
            continue
        entry = entries.setdefault((int(i), arm, int(key)),
                                   {"layers": [], "mode": mode, "allpos": allpos})
        entry["layers"].append(int(layer))
    requests = []
    for (i, arm, key) in relations["req"]:
        if arm != "full":
            continue
        entry = entries[(int(i), arm, int(key))]
        requests.append({"i": int(i), "arm": arm, "key": int(key),
                         "layers": sorted(entry["layers"]), "mode": entry["mode"],
                         "allpos": int(entry["allpos"]) == 1})
    requests.sort(key=lambda r: (r["i"], r["arm"], r["key"]))
    write_json(out / "plan2.json", {
        "requests": requests,
        "nrequests": len(requests),
        "stage2_layers": layers,
        "argmax_logit_layer": best,
        "rule": ("{sweep layers that flipped a copy answer} ∪ {the largest "
                 "mean |dlogit| layer} ∪ {7, 15, 23}"),
        "width": stage1.WIDTH,
    })
    print(f"stage-2 plan: {len(requests)} requests over layers {layers}")


def freeze(a):
    out = a.out
    stage1.input_gate(out)
    if (out / "frozen-stage2.json").exists():
        raise ValueError("stage 2 is already frozen")
    if not (out / "plan2.json").exists():
        raise ValueError("no stage-2 plan to freeze")
    locked = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
              if p.is_file() and not p.name.startswith("server-")
              and p.name != "frozen-stage2.json"}
    sources = [Path(__file__), ROOT / "py/run_mlp_ablation.py",
               ROOT / "py/certificate.py", ROOT / "py/native_trace.py",
               ROOT / "py/benchmark_induction.py", ROOT / "py/run_native_trace2.py",
               ROOT / "docs/native-trace-mlp-prereg.md",
               DL / "mlp_ablation_plan.dl", DL / "mlp_ablation_summary.dl",
               DL / "mlp_ablation_stage2_plan.dl"]
    write_json(out / "frozen-stage2.json", {
        "status": "ready",
        "sha256": locked,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
        "note": "The stage-2 plan was frozen before the first stage-2 intervention request."})
    print(f"stage-2 frozen: {len(locked)} files, {len(sources)} sources")


def validate_freeze(out):
    frozen = read(out / "frozen-stage2.json")
    for name, expected in frozen["sha256"].items():
        if sha256(out / name) != expected:
            raise ValueError(f"frozen file changed: {name}")
    for name, expected in frozen["source_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"frozen source changed: {name}")
    return frozen


def intervene(a):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    from run_native_trace2 import post, server

    out = a.out
    stage1.input_gate(out)
    validate_freeze(out)
    rows = {r["id"]: r for r in read(out / "dataset.json")}
    plan_doc = read(out / "plan2.json")
    references = {int(k): v for k, v in read(out / "references.json").items()}
    donor = {int(k): v for k, v in read(out / "donor.json").items()}
    protocol = read(out / "protocol.json")
    writeback = list(protocol["writeback_layers"])
    width = int(protocol["width"])
    traces = {i: dict(np.load(out / "mlp-traces" / f"{i}.npz")) for i in rows}
    own = {l: {i: traces[i][str(l)] for i in rows} for l in writeback}
    donor_values = {i: {l: own[l][donor[i]] for l in writeback} for i in rows}
    journal = out / "interventions.jsonl"
    cached = {}
    for line in journal.read_text().splitlines():
        record = json.loads(line)
        cached[(record["i"], record["arm"], record["key"])] = record
    planned = {(r["i"], r["arm"], r["key"]) for r in plan_doc["requests"]}
    if not set(cached) <= planned | set(cached):
        raise ValueError("unexpected intervention")
    with server(out, a, "intervene2") as port, journal.open("a") as stream:
        for j, request in enumerate(plan_doc["requests"]):
            i, arm, key = request["i"], request["arm"], request["key"]
            ident = (i, arm, key)
            if ident in cached:
                continue
            row = rows[i]
            patches = stage1.build_patches(request, row, own, donor_values, width)
            start = time.monotonic()
            answer = post(port, row["ctx"], {"patches": patches,
                                              "readouts": [references[i], row["expected"]]})
            logits = dict(answer["logits"])
            record = {"i": i, "arm": arm, "key": key, "answer": answer["next"],
                      "answer_logit": answer["next_logit"],
                      "ref_logit": logits[references[i]],
                      "target_logit": logits[row["expected"]],
                      "npatches": len(patches), "nlayers": len(request["layers"]),
                      "seconds": time.monotonic() - start}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            cached[ident] = record
            if (j + 1) % 100 == 0:
                print(f"intervene2: {j+1}/{len(plan_doc['requests'])}", flush=True)
    print(f"intervene2: {len(planned)} requests")


def evaluate(a):
    """The summary over stage 1 and stage 2 together."""
    out = a.out
    validate_freeze(out)
    rows = read(out / "dataset.json")
    plan_doc = read(out / "plan.json")
    plan2 = read(out / "plan2.json")
    requests = plan_doc["requests"] + plan2["requests"]
    references = {int(k): v for k, v in read(out / "references.json").items()}
    base = {int(k): v for k, v in read(out / "base.json").items()}
    donor = {int(k): v for k, v in read(out / "donor.json").items()}
    records = [json.loads(line) for line in (out / "interventions.jsonl").read_text().splitlines()]
    req_layer = {}
    for request in requests:
        req_layer[(request["i"], request["arm"], request["key"])] = request["layers"]
    facts = {
        "result": "".join(f"{r['i']}\t{r['arm']}\t{r['key']}\t{r['answer']}\t{r['answer_logit']:.17g}"
                          f"\t{r['ref_logit']:.17g}\t{r['target_logit']:.17g}\n" for r in records),
        "req": "".join(f"{r['i']}\t{r['arm']}\t{r['key']}\n" for r in requests),
        "req_layer": "".join(f"{i}\t{a}\t{k}\t{l}\n" for (i, a, k), ls in req_layer.items() for l in ls),
        "ref": "".join(f"{i}\t{t}\n" for i, t in references.items()),
        "row": "".join(f"{r['id']}\t{int(r['negative'])}\t{r['expected']}\n" for r in rows),
        "base": "".join(f"{i}\t{b['ref_logit']:.17g}\t{b['target_logit']:.17g}\n" for i, b in base.items()),
        "donor": "".join(f"{d}\t{i}\n" for i, d in donor.items()),
        "cumul_arm": "".join(f"{k}\n" for k in stage1.CUMUL),
    }
    summary = stage1.checked(out, "summary-stage2", DL / "mlp_ablation_summary.dl",
                              DL / "mlp_ablation_summary.dl", facts)
    relations = summary["relations"]
    write_json(out / "report-stage2.json", {
        "tag": "empirical",
        "scope": "pinned f32 bundle, one checkpoint, run C's 114 contexts, MLP-product interventions",
        "summary": summary,
        "verdict": {
            "h_b_layer_localized": bool(relations["h_b_supported"]),
            "h_b_aggregate": bool(relations["h_b_aggregate"]),
            "h_c_position_localized": bool(relations["h_c_supported"]),
            "h_a_not_the_mlp_path": bool(relations["h_a_supported"]),
            "instrument_ok": bool(relations["instrument_ok"]),
            "consistency_ok": bool(relations["consistency_ok"]),
        },
        "stage2_layers": plan2["stage2_layers"],
        "cost": {"interventions": len(records),
                 "seconds": sum(r.get("seconds", 0.0) for r in records)},
    })
    print(json.dumps({"verdict": {k: bool(v) for k, v in relations.items()
                                  if k in ("h_b_supported", "h_b_aggregate", "h_c_supported",
                                           "h_a_supported", "instrument_ok", "consistency_ok")},
                      "full_flip_layers": relations["full_flip"]}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "freeze", "intervene", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--preflight", type=Path,
                   default=ROOT / "reference/benchmarks/native_trace_preflight")
    p.add_argument("--port", type=int, default=8395)
    a = p.parse_args()
    a.out = a.out.resolve()
    if a.phase == "intervene":
        if not (a.binary and a.bundle):
            p.error("the model stage needs --binary and --bundle")
    {"plan": plan, "freeze": freeze, "intervene": intervene, "evaluate": evaluate}[a.phase](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
