"""Rank with the teammates' pipeline outputs: filter-only, rewrite-only and the full pipeline (DtV).

python pipeline_rank.py --qids query_ids/test500.json \
    --pipeline_out pipeline_outputs_test500.jsonl.gz \
    --dense_run runs/prime/b2_dense_norel.jsonl

  filter-only   original q   ranked within C(q)
  rewrite-only  T^(q)        ranked over all entities
  dtv           T^(q)        ranked within C(q)

A query with a fallback_reason gets B2's ranking in all three runs, so the
variants are always compared under identical fallback conditions.
"""
import argparse
import time
from collections import Counter

from common import load_split, qid_hash, read_pipeline_outputs, read_run, write_run
from dense import DenseIndex, query_prompt, MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--pipeline_out", required=True)
    ap.add_argument("--dense_run", required=True, help="B2 run on the same qids (used for fallbacks)")
    ap.add_argument("--root", default="data")
    ap.add_argument("--emb_dir", default="emb/prime_norel")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _val")
    ap.add_argument("--k", type=int, default=100)
    args = ap.parse_args()

    queries = load_split(args.dataset, args.root, args.split, args.qids)
    pipe = read_pipeline_outputs(args.pipeline_out)
    dense = read_run(args.dense_run)
    index = DenseIndex(args.emb_dir, args.dataset)

    plan = []
    for q, qid, _ in queries:
        rec = pipe.get(qid)
        reason = "missing_output" if rec is None else rec["fallback_reason"]
        if reason is None:
            bad = index.unknown(rec["eligible_ids"])
            if bad:
                print(f"WARNING qid {qid}: {len(bad)} eligible ids are not candidates, ignored")
        plan.append((q, qid, rec, reason))

    t0 = time.time()
    used = [(q, qid, rec) for q, qid, rec, reason in plan if reason is None]
    vq = index.encode([q for q, _, _ in used]) if used else []
    vt = index.encode([rec["rewritten_query"] or q for q, _, rec in used]) if used else []
    vec = {qid: (a, b) for (_, qid, _), a, b in zip(used, vq, vt)}

    out = {"filter_only": [], "rewrite_only": [], "dtv": []}
    for q, qid, rec, reason in plan:
        if reason is not None:
            for name in out:
                d = dense[qid]
                out[name].append({"qid": qid, "ranked": d["ranked"], "scores": d["scores"],
                                  "fallback": reason, "n_eligible": None})
            continue
        v_orig, v_text = vec[qid]
        elig = rec["eligible_ids"]
        for name, v, restrict in (("filter_only", v_orig, elig), ("rewrite_only", v_text, None),
                                  ("dtv", v_text, elig)):
            r, s = index.search(v, args.k, restrict)
            out[name].append({"qid": qid, "ranked": r, "scores": s, "fallback": None, "n_eligible": len(elig)})

    reasons = Counter(reason or "none" for *_, reason in plan)
    for name, rows in out.items():
        write_run(f"runs/{args.dataset}/{name}{args.tag}.jsonl", rows, {
            "system": name, "model": MODEL, "query_prompt": query_prompt(args.dataset),
            "pipeline_out": args.pipeline_out, "dense_run_for_fallback": args.dense_run,
            "n_queries": len(rows), "qid_fingerprint": qid_hash([r["qid"] for r in rows]),
            "fallback_counts": dict(reasons), "seconds": round(time.time() - t0, 1)})
    print("fallbacks:", dict(reasons))


if __name__ == "__main__":
    main()
