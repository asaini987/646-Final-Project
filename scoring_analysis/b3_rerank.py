"""B3: listwise reranking of B2's top 20 with Qwen3-4B (4-bit NF4, thinking off, greedy),
on the fixed 100-query subset.

python b3_rerank.py --qids query_ids/test100.json --dense_run runs/prime/b2_dense_norel.jsonl

Ranks 21-100 keep B2's order, so Recall@20 equals B2's by construction
(evaluate.py checks this). Raw outputs are checkpointed; rerun to resume.
"""
import argparse
import json
import os
import re
import time

from common import load_skb, load_split, node_text, qid_hash, read_run, write_run

MODEL = "Qwen/Qwen3-4B"
SYSTEM = ("You are a search assistant. You rank candidate entities from a knowledge base "
          "by how well each one satisfies ALL requirements of the query, including its "
          "relations to other entities.")


def build_prompt(query, docs):
    lines = [f"[{i + 1}] {d}" for i, d in enumerate(docs)]
    return (f"Query: {query}\n\nCandidates:\n" + "\n".join(lines) +
            f"\n\nRank all {len(docs)} candidates from most to least relevant. "
            "Answer only with identifiers in the form [3] > [1] > [2] ... and nothing else.")


def parse_permutation(text, n):
    """RankGPT-style: keep the first occurrence of each valid id, append missing ids in input order."""
    seen = []
    for m in re.findall(r"\[(\d+)\]", text):
        j = int(m) - 1
        if 0 <= j < n and j not in seen:
            seen.append(j)
    return seen + [j for j in range(n) if j not in seen], len(seen) == n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prime")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qids", required=True, help="query_ids/test100.json")
    ap.add_argument("--dense_run", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--doc_chars", type=int, default=600)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    queries = load_split(args.dataset, args.root, args.split, args.qids)
    skb = load_skb(args.dataset, args.root)
    dense = read_run(args.dense_run)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    model.eval()

    out = f"runs/{args.dataset}/b3_rerank.jsonl"
    raw_path = out.replace(".jsonl", ".raw.jsonl")
    done = {}
    if os.path.exists(raw_path):
        with open(raw_path) as f:
            done = {r["qid"]: r for r in map(json.loads, f)}

    t0 = time.time()
    with open(raw_path, "a") as raw:
        for q, qid, _ in queries:
            if qid in done:
                continue
            top_ids = dense[qid]["ranked"][:args.top]
            docs = [node_text(skb, i, max_chars=args.doc_chars).replace("\n", " ") for i in top_ids]
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(q, docs)}]
            prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
            enc = tok(prompt_text, return_tensors="pt").to(model.device)
            ids = enc["input_ids"]
            t1 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=8 * args.top, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            perm, complete = parse_permutation(text, len(top_ids))
            rec = {"qid": qid, "top_ids": top_ids, "perm": perm, "complete": complete, "output": text,
                   "prompt_tokens": int(ids.shape[1]), "seconds": round(time.time() - t1, 2)}
            raw.write(json.dumps(rec) + "\n")
            raw.flush()
            done[qid] = rec
            print(f"qid {qid}: complete={complete} {rec['seconds']}s")

    rows = []
    for _, qid, _ in queries:
        r = done[qid]
        head = [r["top_ids"][j] for j in r["perm"]]
        rows.append({"qid": qid, "ranked": head + dense[qid]["ranked"][args.top:], "scores": []})
    write_run(out, rows, {
        "system": "B3 B2 + listwise rerank", "llm": MODEL, "quant": "bnb nf4, fp16 compute",
        "thinking": False, "decoding": "greedy", "top": args.top, "doc_chars": args.doc_chars,
        "n_queries": len(rows), "qid_fingerprint": qid_hash([r["qid"] for r in rows]),
        "complete_permutations": sum(done[qid]["complete"] for _, qid, _ in queries),
        "llm_calls": len(rows), "mean_seconds_per_call": round(
            sum(done[qid].get("seconds", 0) for _, qid, _ in queries) / max(len(rows), 1), 2),
        "seconds_this_session": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
