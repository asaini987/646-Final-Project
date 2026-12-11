"""Fix the shared query IDs once, before any run. Everyone uses these files.

python make_query_ids.py            # writes query_ids/*.json and prints fingerprints

  test500.json     500 test queries, random with a fixed seed (all systems except B3)
  test100.json     100 of those 500, random with the same seed (B3 comparison)
  val_check.json   3 validation queries for the end-to-end check before the full run

Only load_qa is needed; the knowledge base is not downloaded.
"""
import argparse
import json
import os
import random

from common import load_queries, qid_hash


def write(path, qids, meta):
    with open(path, "w") as f:
        json.dump({**meta, "n": len(qids), "fingerprint": qid_hash(qids), "qids": qids}, f, indent=1)
    print(f"{path}: n={len(qids)} fingerprint={qid_hash(qids)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=646)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--n_small", type=int, default=100)
    ap.add_argument("--n_val", type=int, default=3)
    ap.add_argument("--out", default="query_ids")
    args = ap.parse_args()

    test = sorted(qid for _, qid, _ in load_queries(args.dataset, args.root, "test"))
    val = sorted(qid for _, qid, _ in load_queries(args.dataset, args.root, "val"))
    rng = random.Random(args.seed)
    q500 = sorted(rng.sample(test, args.n))
    q100 = sorted(rng.sample(q500, args.n_small))
    qval = sorted(rng.sample(val, args.n_val))

    os.makedirs(args.out, exist_ok=True)
    meta = {"dataset": args.dataset, "seed": args.seed, "sampler": "random.Random(seed).sample, sorted",
            "test_split_size": len(test), "val_split_size": len(val)}
    write(f"{args.out}/test500.json", q500, {**meta, "split": "test"})
    write(f"{args.out}/test100.json", q100, {**meta, "split": "test", "subset_of": "test500.json"})
    write(f"{args.out}/val_check.json", qval, {**meta, "split": "val"})


if __name__ == "__main__":
    main()
