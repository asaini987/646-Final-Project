"""Switch to the query set of an existing pipeline run (e.g. the seed-0 manifest).

python import_manifest.py --manifest query_manifest.json \
    --pipeline_out prime_candidates_entity_context_500.jsonl

Writes query_ids/test500.json (test_query_ids, order kept), query_ids/test100.json
(reranker_query_ids) and query_ids/check3.json (3 test queries for the end-to-end
check: two with a candidate set, one fallback). Earlier files whose query set
differs are moved to query_ids_old/ first, so nothing is silently mixed.
"""
import argparse
import json
import os
import shutil

from common import qid_hash, read_pipeline_outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pipeline_out", required=True)
    ap.add_argument("--out", default="query_ids")
    args = ap.parse_args()

    m = json.load(open(args.manifest))
    q500 = [int(x) for x in m["test_query_ids"]]
    q100 = [int(x) for x in m["reranker_query_ids"]]
    assert len(set(q500)) == len(q500), "duplicate qids in test_query_ids"
    assert set(q100) <= set(q500), "reranker_query_ids is not a subset of test_query_ids"
    pipe = read_pipeline_outputs(args.pipeline_out)
    missing = [q for q in q500 if q not in pipe]
    extra = [q for q in pipe if q not in set(q500)]
    print(f"pipeline file: {len(pipe)} queries; missing from it: {len(missing)}; not in manifest: {len(extra)}")

    with_c = [q for q in q100 if pipe.get(q, {}).get("fallback_reason") is None][:2]
    fallback = [q for q in q100 if pipe.get(q, {}).get("fallback_reason") is not None][:1]
    check = with_c + fallback

    os.makedirs(args.out, exist_ok=True)
    for name in ("test500.json", "test100.json"):
        p = f"{args.out}/{name}"
        if os.path.exists(p):
            old = json.load(open(p))
            if old.get("fingerprint") not in (qid_hash(q500), qid_hash(q100)):
                os.makedirs("query_ids_old", exist_ok=True)
                shutil.move(p, f"query_ids_old/{name}")
                print(f"moved the earlier {name} (fingerprint {old.get('fingerprint')}) to query_ids_old/")

    meta = {"dataset": m.get("dataset", "prime"), "split": m.get("split", "test"),
            "seed": m.get("seed"), "source": os.path.basename(args.manifest)}
    for name, qids, extra_meta in (("test500.json", q500, {}),
                                   ("test100.json", q100, {"subset_of": "test500.json"}),
                                   ("check3.json", check, {"purpose": "end-to-end check before the full run"})):
        with open(f"{args.out}/{name}", "w") as f:
            json.dump({**meta, **extra_meta, "n": len(qids), "fingerprint": qid_hash(qids), "qids": qids}, f, indent=1)
        print(f"{args.out}/{name}: n={len(qids)} fingerprint={qid_hash(qids)}")


if __name__ == "__main__":
    main()
