"""Dataset numbers for the report: Prime size, the 500-query sample, answers per query.

python stats.py --qids query_ids/test500.json
"""
import argparse

import numpy as np

from common import load_skb, load_split, qid_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--qids", default="query_ids/test500.json")
    ap.add_argument("--root", default="data")
    args = ap.parse_args()

    skb = load_skb(args.dataset, args.root)
    print(f"nodes={skb.num_nodes()} edges={skb.num_edges()} candidates={len(skb.candidate_ids)}")
    print(f"node types={skb.node_type_lst()}")
    print(f"relation types={skb.rel_type_lst()}")
    full = load_split(args.dataset, args.root, "test")
    sample = load_split(args.dataset, args.root, "test", args.qids)
    for name, qs in (("full test", full), ("sample", sample)):
        n = [len(a) for _, _, a in qs]
        print(f"{name}: {len(qs)} queries, answers/query mean={np.mean(n):.2f} median={np.median(n):.0f} "
              f"max={max(n)}, multi-answer={sum(x > 1 for x in n)}")
    print(f"sample fingerprint {qid_hash([q for _, q, _ in sample])}")


if __name__ == "__main__":
    main()
