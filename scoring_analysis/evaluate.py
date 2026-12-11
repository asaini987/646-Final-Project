"""Score runs on a shared query set and compare each to a base run.

# all systems on the 500
python evaluate.py --qids query_ids/test500.json --base runs/prime/b2_dense_norel.jsonl \
  --runs runs/prime/b1_bm25_norel.jsonl runs/prime/filter_only.jsonl \
         runs/prime/rewrite_only.jsonl runs/prime/dtv.jsonl --out results/test500.json

# the 100-query comparison against B3
python evaluate.py --qids query_ids/test100.json --base runs/prime/b3_rerank.jsonl \
  --runs runs/prime/b1_bm25_norel.jsonl runs/prime/b2_dense_norel.jsonl runs/prime/filter_only.jsonl \
         runs/prime/rewrite_only.jsonl runs/prime/dtv.jsonl --out results/test100.json

Runs scored on the 500 are restricted to the 100 automatically. Differences are
(run - base) with 95% paired-bootstrap CIs and randomization p-values,
Holm-adjusted within each metric across all comparisons.
"""
import argparse
import json
import os

from common import METRICS, evaluate_run, holm, load_split, paired_test, qid_hash, read_run


def name_of(path):
    return os.path.basename(path).replace(".jsonl", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()

    queries = load_split(args.dataset, args.root, args.split, args.qids)
    print(f"{len(queries)} queries, fingerprint {qid_hash([qid for _, qid, _ in queries])}\n")
    paths = [args.base] + [p for p in args.runs if p != args.base]
    means, per_q = {}, {}
    for p in paths:
        means[p], per_q[p] = evaluate_run(read_run(p), queries)

    print("| System | " + " | ".join(METRICS) + " |\n|---|" + "---|" * len(METRICS))
    for p in paths:
        print(f"| {name_of(p)} | " + " | ".join(f"{100 * means[p][m]:.1f}" for m in METRICS) + " |")
    print("\nLaTeX rows:")
    for p in paths:
        print(f"{name_of(p)} & " + " & ".join(f"{100 * means[p][m]:.1f}" for m in METRICS) + " \\\\")

    comps = {}
    for p in paths[1:]:
        for m in METRICS:
            comps[(p, m)] = paired_test(per_q[args.base], per_q[p], m, n=args.n_boot)
    adj = {}
    for m in METRICS:
        adj.update({k: v for k, v in holm({(p, m): comps[(p, m)][2] for p in paths[1:]}).items()})
    if comps:
        print(f"\nDifferences vs {name_of(args.base)} (points; Holm-adjusted p within each metric):")
        for (p, m), (d, (lo, hi), pv) in comps.items():
            star = " *" if adj[(p, m)] < 0.05 else ""
            print(f"  {name_of(p):22s} {m:10s} {100 * d:+6.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] "
                  f"p={pv:.4f} p_holm={adj[(p, m)]:.4f}{star}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"qids": args.qids, "n": len(queries), "base": name_of(args.base),
                       "means": {name_of(p): means[p] for p in paths},
                       "comparisons": [{"run": name_of(p), "metric": m, "diff": d, "ci": ci, "p": pv,
                                        "p_holm": adj[(p, m)]} for (p, m), (d, ci, pv) in comps.items()],
                       "per_query": {name_of(p): per_q[p] for p in paths}}, f, indent=1)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
