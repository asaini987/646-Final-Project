"""B1: BM25 (bm25s) over serialized entity text, scored on the shared query set.

python b1_bm25.py --qids query_ids/test500.json
python b1_bm25.py --qids query_ids/test500.json --add_rel     # +relations variant (RQ1)

The index is saved to bm25_index/<dataset>_<rel|norel>/ and reused by later
calls (e.g. check_one.py), so it is built only once.
"""
import os
# bm25s starts JAX on import, and JAX would otherwise reserve 75% of the GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import os
import time

import bm25s
import numpy as np
from tqdm import tqdm

from common import load_skb, load_split, node_text, qid_hash, write_run


def build_or_load(args):
    rel = "rel" if args.add_rel else "norel"
    path = f"{args.index_dir}/{args.dataset}_{rel}"
    if os.path.exists(f"{path}/ids.npy"):
        return bm25s.BM25.load(path), np.load(f"{path}/ids.npy"), 0.0
    skb = load_skb(args.dataset, args.root)
    cands = np.asarray(list(skb.candidate_ids), dtype=np.int64)
    t0 = time.time()
    corpus = [node_text(skb, int(i), add_rel=args.add_rel) for i in tqdm(cands, desc="entity text")]
    retriever = bm25s.BM25(k1=args.k1, b=args.b)
    retriever.index(bm25s.tokenize(corpus, stopwords="en"))
    os.makedirs(path, exist_ok=True)
    retriever.save(path)
    np.save(f"{path}/ids.npy", cands)
    return retriever, cands, time.time() - t0


def search(retriever, cands, texts, k):
    docs, scores = retriever.retrieve(bm25s.tokenize(list(texts), stopwords="en"), k=k)
    return [([int(cands[j]) for j in docs[i]], [float(s) for s in scores[i]]) for i in range(len(texts))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qids", required=True, help="query_ids/test500.json")
    ap.add_argument("--add_rel", action="store_true")
    ap.add_argument("--root", default="data")
    ap.add_argument("--index_dir", default="bm25_index")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()

    queries = load_split(args.dataset, args.root, args.split, args.qids)
    retriever, cands, index_s = build_or_load(args)
    t0 = time.time()
    res = search(retriever, cands, [q for q, _, _ in queries], args.k)
    rows = [{"qid": qid, "ranked": r, "scores": s} for (_, qid, _), (r, s) in zip(queries, res)]
    rel = "rel" if args.add_rel else "norel"
    write_run(f"runs/{args.dataset}/b1_bm25_{rel}.jsonl", rows, {
        "system": "B1 BM25 (bm25s)", "k1": args.k1, "b": args.b, "stopwords": "en",
        "add_rel": args.add_rel, "n_queries": len(rows), "qid_fingerprint": qid_hash([r["qid"] for r in rows]),
        "n_candidates": len(cands), "index_seconds": round(index_s, 1),
        "search_seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
