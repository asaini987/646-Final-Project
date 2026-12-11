"""Analysis from saved outputs: sanity checks, fallbacks, answer loss,
relational/textual error attribution (RQ1), and the ranking oracle (RQ3).

python analysis.py --qids query_ids/test500.json --qids_small query_ids/test100.json \
  --pipeline_out pipeline_outputs_test500.jsonl.gz \
  --b1 runs/prime/b1_bm25_norel.jsonl --b2 runs/prime/b2_dense_norel.jsonl \
  --b3 runs/prime/b3_rerank.jsonl --dtv runs/prime/dtv.jsonl

Writes analysis/*.csv and analysis/summary.json; prints the main tables.

Definitions (as in the milestone report):
  non-fallback   the pipeline produced a candidate set C(q) (fallback_reason is null)
  answer loss    a labeled answer a in A(q) is not in C(q)
  eligible       non-fallback, C(q) != U, and A(q) is a subset of C(q)
  relational     wrong top-1 entity v (v not in A(q)) with v not in C(q)
  textual        wrong top-1 entity v with v in C(q)
  ranking oracle labeled answers already in C(q) moved to the top of DtV's list
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

from common import METRICS, evaluate_run, load_qids, load_split, read_pipeline_outputs, read_run


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def path_bucket(rec):
    pl = rec.get("path_lengths", rec.get("path_length"))
    if pl is None or pl == [] or pl == "":
        return "unknown"
    if not isinstance(pl, (list, tuple)):
        pl = [pl]
    m = max(int(x) for x in pl)
    return f"{m}-hop" if m < 3 else "3+-hop"


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(title, rows):
    print(f"\n== {title} ==")
    if not rows:
        print("(none)")
        return
    keys = list(rows[0])
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r[k]) for k in keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--qids_small", help="100-query subset (for B3 attribution)")
    ap.add_argument("--pipeline_out", required=True)
    ap.add_argument("--b1", required=True)
    ap.add_argument("--b2", required=True)
    ap.add_argument("--b3")
    ap.add_argument("--dtv", required=True)
    ap.add_argument("--n_candidates", type=int, default=None,
                    help="|U|; read from the B2 embedding ids if omitted")
    ap.add_argument("--emb_dir", default="emb/prime_norel")
    ap.add_argument("--root", default="data")
    ap.add_argument("--out_dir", default="analysis")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    queries = load_split(args.dataset, args.root, args.split, args.qids)
    ans = {qid: set(a) for _, qid, a in queries}
    pipe = read_pipeline_outputs(args.pipeline_out)
    runs = {"B1": read_run(args.b1), "B2": read_run(args.b2), "DtV": read_run(args.dtv)}
    if args.b3:
        runs["B3"] = read_run(args.b3)
    small = set(load_qids(args.qids_small)) if args.qids_small else set()
    n_u = args.n_candidates or len(np.load(f"{args.emb_dir}/ids.npy"))
    summary = {"n_queries": len(queries), "n_candidates_U": n_u}

    # ---------------------------------------------------------- sanity checks
    _, pq2 = evaluate_run(runs["B2"], queries)
    checks = []
    if "B3" in runs:
        sq = [x for x in queries if x[1] in small] or [x for x in queries if x[1] in runs["B3"]]
        _, pq3 = evaluate_run(runs["B3"], sq)
        same = all(abs(pq3[q]["recall@20"] - pq2[q]["recall@20"]) < 1e-9 for q in pq3)
        checks.append({"check": "B3 Recall@20 equals B2 on every reranked query", "pass": same})
    m1, _ = evaluate_run(runs["B1"], queries)
    checks.append({"check": f"B1 Hit@1 near reported 16.7 (ours {100 * m1['hit@1']:.1f})",
                   "pass": abs(100 * m1["hit@1"] - 16.7) < 6.0})
    table("Sanity checks (must pass before reporting)", checks)
    summary["checks"] = checks

    # ---------------------------------------------------------- per-query records
    per = {}
    for _, qid, _ in queries:
        rec = pipe.get(qid)
        reason = "missing_output" if rec is None else rec["fallback_reason"]
        elig = None if rec is None else rec["eligible_ids"]
        cset = set(elig) if elig else set()
        a = ans[qid]
        per[qid] = {
            "qid": qid, "fallback": reason or "", "bucket": path_bucket(rec or {}),
            "n_eligible": len(elig) if elig is not None else "",
            "n_answers": len(a),
            "answers_in_C": len(a & cset) if elig is not None else "",
            "answer_loss": (len(a - cset) > 0) if elig is not None else "",
            "eligible": reason is None and 0 < len(cset) < n_u and a <= cset,
        }

    # ---------------------------------------------------------- fallbacks
    reasons = Counter(p["fallback"] or "none (pipeline used)" for p in per.values())
    fb_rows = [{"reason": r, "queries": c, "share_%": pct(c, len(per))} for r, c in reasons.most_common()]
    table("Fallbacks", fb_rows)
    write_csv(f"{args.out_dir}/fallbacks.csv", fb_rows)
    by_bucket = defaultdict(Counter)
    for p in per.values():
        by_bucket[p["bucket"]]["fallback" if p["fallback"] else "pipeline"] += 1
    fbb = [{"path_length": b, "queries": sum(c.values()), "fallback_%": pct(c["fallback"], sum(c.values()))}
           for b, c in sorted(by_bucket.items())]
    table("Fallback rate by parsed path length", fbb)
    summary["fallbacks"] = fb_rows

    # ---------------------------------------------------------- answer loss and |C|
    nf = [p for p in per.values() if not p["fallback"]]
    with_c = [p for p in per.values() if p["n_eligible"] != ""]
    sizes = np.array([p["n_eligible"] for p in nf]) if nf else np.array([0])
    loss_rows = [
        {"measure": "non-fallback queries", "value": len(nf), "of": len(per)},
        {"measure": "lose >=1 answer", "value": sum(p["answer_loss"] for p in nf), "of": len(nf)},
        {"measure": "lose all answers", "value": sum(p["answers_in_C"] == 0 for p in nf), "of": len(nf)},
        {"measure": "answer recall within C(q), %",
         "value": round(100 * float(np.mean([p["answers_in_C"] / p["n_answers"] for p in nf])), 1) if nf else None,
         "of": len(nf)},
        {"measure": "C(q) = U (no filtering)", "value": sum(p["n_eligible"] == n_u for p in nf), "of": len(nf)},
        {"measure": "eligible for attribution", "value": sum(p["eligible"] for p in per.values()), "of": len(per)},
        {"measure": "|C(q)| median", "value": int(np.median(sizes)), "of": len(nf)},
        {"measure": "|C(q)| 90th percentile", "value": int(np.percentile(sizes, 90)), "of": len(nf)},
        {"measure": "fallback queries that still had C(q) (answer loss among them)",
         "value": sum(bool(p["answer_loss"]) for p in with_c if p["fallback"]),
         "of": sum(1 for p in with_c if p["fallback"])},
    ]
    for r in loss_rows:
        r["share_%"] = pct(r["value"], r["of"]) if isinstance(r["value"], int) and "%" not in r["measure"] \
            and "median" not in r["measure"] and "percentile" not in r["measure"] else ""
    table("Answer loss and candidate-set size", loss_rows)
    write_csv(f"{args.out_dir}/answer_loss.csv", loss_rows)
    summary["answer_loss"] = loss_rows

    # ---------------------------------------------------------- RQ1 attribution
    attr_rows, top5_rows = [], []
    for sysname in [s for s in ("B1", "B2", "B3") if s in runs]:
        run = runs[sysname]
        groups = defaultdict(Counter)
        viol = defaultdict(lambda: [0, 0])
        for p in per.values():
            qid = p["qid"]
            if not p["eligible"] or qid not in run or (sysname == "B3" and small and qid not in small):
                continue
            cset = set(pipe[qid]["eligible_ids"])
            ranked, a = run[qid]["ranked"], ans[qid]
            if not ranked:
                continue
            for key in ("all", p["bucket"]):
                groups[key]["eligible"] += 1
                if ranked[0] in a:
                    groups[key]["correct"] += 1
                elif ranked[0] in cset:
                    groups[key]["textual"] += 1
                else:
                    groups[key]["relational"] += 1
                non_ans = [v for v in ranked[:5] if v not in a]
                viol[key][0] += sum(v not in cset for v in non_ans)
                viol[key][1] += len(non_ans)
        for key in sorted(groups, key=lambda k: (k != "all", k)):
            g = groups[key]
            err = g["relational"] + g["textual"]
            attr_rows.append({"system": sysname, "path_length": key, "eligible_queries": g["eligible"],
                              "top1_errors": err, "relational": g["relational"], "textual": g["textual"],
                              "relational_%": pct(g["relational"], err), "textual_%": pct(g["textual"], err)})
            top5_rows.append({"system": sysname, "path_length": key,
                              "non_answers_in_top5": viol[key][1],
                              "violating_C_%": pct(viol[key][0], viol[key][1])})
    table("RQ1: top-1 error attribution on eligible queries", attr_rows)
    table("RQ1: share of top-5 non-answers outside C(q)", top5_rows)
    write_csv(f"{args.out_dir}/attribution.csv", attr_rows)
    write_csv(f"{args.out_dir}/attribution_top5.csv", top5_rows)
    summary["attribution"] = attr_rows
    summary["attribution_top5"] = top5_rows

    # ---------------------------------------------------------- RQ3 ranking oracle
    dtv = runs["DtV"]
    oracle = {}
    for p in per.values():
        qid = p["qid"]
        ranked = dtv[qid]["ranked"] if qid in dtv else []
        if p["fallback"]:
            oracle[qid] = {"qid": qid, "ranked": ranked}
            continue
        good = sorted(ans[qid] & set(pipe[qid]["eligible_ids"]))
        oracle[qid] = {"qid": qid, "ranked": (good + [v for v in ranked if v not in set(good)])[:100]}
    nf_q = [x for x in queries if not per[x[1]]["fallback"]]
    o_rows = []
    for label, qs in (("all queries", queries), ("non-fallback only", nf_q)):
        if not qs:
            continue
        md, _ = evaluate_run(dtv, qs)
        mo, _ = evaluate_run(oracle, qs)
        o_rows.append({"queries": label, "n": len(qs), "system": "DtV",
                       **{m: round(100 * md[m], 1) for m in METRICS}})
        o_rows.append({"queries": label, "n": len(qs), "system": "DtV + ranking oracle",
                       **{m: round(100 * mo[m], 1) for m in METRICS}})
        o_rows.append({"queries": label, "n": len(qs), "system": "ranking loss (oracle - DtV)",
                       **{m: round(100 * (mo[m] - md[m]), 1) for m in METRICS}})
    table("RQ3: ranking oracle", o_rows)
    write_csv(f"{args.out_dir}/ranking_oracle.csv", o_rows)
    with open(f"{args.out_dir}/dtv_ranking_oracle.jsonl", "w") as f:
        for r in oracle.values():
            f.write(json.dumps(r) + "\n")
    summary["ranking_oracle"] = o_rows

    write_csv(f"{args.out_dir}/per_query.csv", list(per.values()))
    with open(f"{args.out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"\nsaved tables in {args.out_dir}/")


if __name__ == "__main__":
    main()
