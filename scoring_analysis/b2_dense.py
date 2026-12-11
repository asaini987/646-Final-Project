"""B2: zero-shot dense retrieval with Qwen3-Embedding-0.6B.

Step 1 (GPU, ~1 h for Prime, resumable: just rerun after a timeout):
    python b2_dense.py --embed_only
Step 2 (score the shared queries):
    python b2_dense.py --qids query_ids/test500.json

The corpus vectors in emb/<dataset>_<rel|norel>/ are reused by pipeline_rank.py.
"""
import argparse
import time

from common import load_skb, load_split, node_text, qid_hash, write_run
from dense import DenseIndex, embed_corpus, load_model, query_prompt, MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qids", help="query_ids/test500.json")
    ap.add_argument("--embed_only", action="store_true", help="only build the corpus embeddings")
    ap.add_argument("--add_rel", action="store_true")
    ap.add_argument("--root", default="data")
    ap.add_argument("--emb_dir", default="emb")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--shard", type=int, default=20000)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--max_chars", type=int, default=4000)
    args = ap.parse_args()

    rel = "rel" if args.add_rel else "norel"
    emb_dir = f"{args.emb_dir}/{args.dataset}_{rel}"
    model = load_model(args.max_len)

    t0 = time.time()
    try:
        DenseIndex(emb_dir, args.dataset)  # all shards present: nothing to embed
    except (FileNotFoundError, ValueError):
        skb = load_skb(args.dataset, args.root)
        ids = [int(i) for i in skb.candidate_ids]
        embed_corpus(model, lambda chunk: [node_text(skb, i, args.add_rel, args.max_chars) for i in chunk],
                     ids, emb_dir, args.shard, args.batch)
    embed_s = time.time() - t0
    if args.embed_only:
        print(f"corpus embeddings in {emb_dir} ({embed_s:.0f}s this session)")
        return
    if not args.qids:
        ap.error("--qids is required unless --embed_only")

    queries = load_split(args.dataset, args.root, args.split, args.qids)
    index = DenseIndex(emb_dir, args.dataset, model)
    t0 = time.time()
    qvec = index.encode([q for q, _, _ in queries], args.batch)
    rows = []
    for (_, qid, _), v in zip(queries, qvec):
        r, s = index.search(v, args.k)
        rows.append({"qid": qid, "ranked": r, "scores": s})
    write_run(f"runs/{args.dataset}/b2_dense_{rel}.jsonl", rows, {
        "system": "B2 dense", "model": MODEL, "dtype": "fp16", "max_len": args.max_len,
        "max_chars": args.max_chars, "add_rel": args.add_rel, "query_prompt": query_prompt(args.dataset),
        "n_queries": len(rows), "qid_fingerprint": qid_hash([r["qid"] for r in rows]),
        "n_candidates": len(index.ids), "embed_seconds_this_session": round(embed_s, 1),
        "search_seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
