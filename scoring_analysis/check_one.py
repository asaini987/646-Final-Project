"""End-to-end check on the validation queries, before the full run.

python check_one.py --qids query_ids/val_check.json --pipeline_out pipeline_outputs_val.jsonl

For each validation query it prints the query, its labeled answers, what the
pipeline file says (fallback, rewritten query, |C(q)|, answers kept in C(q)),
and where the first answer lands in BM25, dense, filter-only, rewrite-only and
the full pipeline. Needs the BM25 index and the corpus embeddings already built
(b1_bm25.py and b2_dense.py --embed_only).
"""
import os
# bm25s starts JAX on import, and JAX would otherwise reserve 75% of the GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse

import bm25s
import numpy as np

from common import load_skb, load_split, per_query_metrics, read_pipeline_outputs
from dense import DenseIndex


def first_rank(ranked, answers):
    return next((i + 1 for i, v in enumerate(ranked) if v in answers), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="val")
    ap.add_argument("--qids", default="query_ids/val_check.json")
    ap.add_argument("--pipeline_out", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--bm25_dir", default="bm25_index/prime_norel")
    ap.add_argument("--emb_dir", default="emb/prime_norel")
    ap.add_argument("--no_names", action="store_true", help="skip loading the SKB for entity names")
    args = ap.parse_args()

    queries = load_split(args.dataset, args.root, args.split, args.qids)
    pipe = read_pipeline_outputs(args.pipeline_out)
    skb = None if args.no_names else load_skb(args.dataset, args.root)
    bm25, bm25_ids = bm25s.BM25.load(args.bm25_dir), np.load(f"{args.bm25_dir}/ids.npy")
    index = DenseIndex(args.emb_dir, args.dataset)

    def name(i):
        try:
            return f"{i} ({skb[i].name})" if skb is not None else str(i)
        except Exception:
            return str(i)

    for q, qid, a in queries:
        a = set(a)
        print("=" * 78)
        print(f"qid {qid}: {q}")
        print(f"answers ({len(a)}): " + ", ".join(name(i) for i in sorted(a)[:5]) + (" ..." if len(a) > 5 else ""))
        rec = pipe.get(qid)
        if rec is None:
            print("PIPELINE: no line for this qid in the pipeline file -> would be scored as fallback")
            continue
        elig = rec["eligible_ids"]
        print(f"PIPELINE: fallback={rec['fallback_reason']}  rewritten_query={rec['rewritten_query']!r}")
        if elig is not None:
            kept = a & set(elig)
            print(f"          |C(q)|={len(elig)}  answers kept in C(q): {len(kept)}/{len(a)}"
                  f"  unknown ids: {len(index.unknown(elig))}")
        if rec.get("anchors"):
            print(f"          anchors: {rec['anchors']}")

        docs, _ = bm25.retrieve(bm25s.tokenize([q], stopwords="en"), k=100)
        results = {"B1 BM25": [int(bm25_ids[j]) for j in docs[0]]}
        v_q = index.encode([q])[0]
        results["B2 dense"] = index.search(v_q)[0]
        if rec["fallback_reason"] is None:
            v_t = index.encode([rec["rewritten_query"] or q])[0]
            results["filter-only"] = index.search(v_q, restrict=elig)[0]
            results["rewrite-only"] = index.search(v_t)[0]
            results["full pipeline"] = index.search(v_t, restrict=elig)[0]
        else:
            print("          (fallback: all pipeline variants = B2 dense)")
        print(f"\n  {'system':15s} {'1st answer rank':>15s}  hit@1  hit@5  R@20   MRR   top-3")
        for sysname, ranked in results.items():
            m = per_query_metrics(ranked, a)
            r = first_rank(ranked, a)
            print(f"  {sysname:15s} {str(r) if r else '>100':>15s}  {m['hit@1']:.0f}      {m['hit@5']:.0f}"
                  f"     {m['recall@20']:.2f}  {m['mrr']:.2f}  {ranked[:3]}")
    print("=" * 78)
    print("Check: file loads, qids match, |C(q)| and answers-in-C look sensible, and ranks are not all '>100'.")


if __name__ == "__main__":
    main()
