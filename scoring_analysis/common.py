"""Shared helpers for the STaRK-Prime final-project runs.

Run files are JSONL, one line per query:
  {"qid": int, "ranked": [node_id, ...], "scores": [float, ...],
   "fallback": null | reason, "n_eligible": int | null}
Rankings are over skb.candidate_ids (all Prime entities), top 100 stored.
"""
import os
# bm25s starts JAX on import, and JAX would otherwise reserve 75% of the GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import gzip
import hashlib
import json
import os
import time

import numpy as np

METRICS = ["hit@1", "hit@5", "recall@20", "mrr"]
FALLBACK_REASONS = {"invalid_json", "unresolved_anchor", "unsupported_logic",
                    "empty_candidates", "no_structure", "missing_output"}
# The pipeline half writes some fields under other names; both spellings are read.
FIELD_ALIASES = {"query_id": "qid", "eligible_entity_ids": "eligible_ids", "linked_anchors": "anchors"}
REASON_ALIASES = {"empty_candidate_set": "empty_candidates"}


# ----------------------------------------------------------------- data
def load_queries(name="prime", root="data", split="test", human=False):
    """All queries of one split as a list of (query, qid, answer_ids). Does not load the SKB."""
    from stark_qa import load_qa

    qa = load_qa(name, root=root, human_generated_eval=human)
    idx = (qa.split_indices["human_generated_eval"] if human else qa.get_idx_split()[split]).tolist()
    rows = qa.data.set_index("id")
    out = []
    for i in idx:
        qid = int(qa.indices[i])
        r = rows.loc[qid]
        out.append((r["query"], qid, [int(a) for a in eval(r["answer_ids"])]))
    return out


def load_skb(name="prime", root="data"):
    from stark_qa import load_skb as _load

    return _load(name, root=root, download_processed=True)


def load_qids(path):
    """Read qids from a query_ids/*.json file, a plain list, or a manifest with test_query_ids."""
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, dict):
        d = d["qids"] if "qids" in d else d["test_query_ids"]
    return [int(x) for x in d]


def qid_hash(qids):
    """Short fingerprint so teammates can confirm they use the same query set."""
    return hashlib.sha256(",".join(map(str, sorted(qids))).encode()).hexdigest()[:12]


def select(queries, qids):
    by_id = {qid: (q, qid, a) for q, qid, a in queries}
    missing = [x for x in qids if x not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} qids not in this split, e.g. {missing[:5]}")
    return [by_id[x] for x in qids]


def load_split(name, root, split, qids_file=None, human=False):
    qs = load_queries(name, root, split, human)
    return select(qs, load_qids(qids_file)) if qids_file else qs


def node_text(skb, idx, add_rel=False, max_chars=None):
    """Serialized entity text (STaRK get_doc_info). Same text for B1, B2 and the pipeline ranker."""
    text = skb.get_doc_info(idx, add_rel=add_rel, compact=True)
    return text[:max_chars] if max_chars else text


# ----------------------------------------------------------------- run files
def write_run(path, rows, meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(path.replace(".jsonl", ".meta.json"), "w") as f:
        json.dump({**meta, "written": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)


def read_run(path):
    with open(path) as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def read_pipeline_outputs(path):
    """Read the teammates' parsing/linking/traversal file (see INTERFACE.md).

    Returns {qid: record}. Each record is normalized so that
    record["fallback_reason"] is None exactly when record["eligible_ids"]
    is a non-empty list the ranker can use.
    """
    opener = gzip.open if path.endswith(".gz") else open
    out, problems = {}, []
    with opener(path, "rt") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            for old, new in FIELD_ALIASES.items():
                if old in r and new not in r:
                    r[new] = r.pop(old)
            if r.get("fallback_reason") in REASON_ALIASES:
                r["fallback_reason"] = REASON_ALIASES[r["fallback_reason"]]
            if "qid" not in r:
                problems.append(f"line {n}: no qid")
                continue
            qid = int(r["qid"])
            reason = r.get("fallback_reason")
            elig = r.get("eligible_ids")
            if reason is not None and reason not in FALLBACK_REASONS:
                problems.append(f"qid {qid}: unknown fallback_reason '{reason}'")
            if reason is None:
                if elig is None:
                    reason = "no_structure"
                elif len(elig) == 0:
                    reason = "empty_candidates"
            r["qid"] = qid
            r["fallback_reason"] = reason
            r["eligible_ids"] = None if elig is None else [int(x) for x in elig]
            r["rewritten_query"] = (r.get("rewritten_query") or "").strip()
            if qid in out:
                problems.append(f"qid {qid}: duplicate line, keeping the last")
            out[qid] = r
    for p in problems[:20]:
        print("WARNING pipeline outputs:", p)
    return out


# ----------------------------------------------------------------- metrics
def per_query_metrics(ranked, answers):
    """STaRK metrics for one query; MRR over the stored top 100 (0 if no answer there)."""
    ans = set(answers)
    hits = [n in ans for n in ranked]
    first = next((i for i, h in enumerate(hits) if h), None)
    return {
        "hit@1": float(any(hits[:1])),
        "hit@5": float(any(hits[:5])),
        "recall@20": sum(hits[:20]) / max(len(ans), 1),
        "mrr": 0.0 if first is None else 1.0 / (first + 1),
    }


def evaluate_run(run, queries):
    """Returns (mean metrics, per-query metrics by qid). A query missing from the run scores 0."""
    per_q, missing = {}, 0
    for _, qid, ans in queries:
        if qid not in run:
            missing += 1
        per_q[qid] = per_query_metrics(run[qid]["ranked"] if qid in run else [], ans)
    if missing:
        print(f"WARNING: {missing} queries missing from run; scored as 0")
    means = {m: float(np.mean([v[m] for v in per_q.values()])) for m in METRICS}
    return means, per_q


def paired_test(per_a, per_b, metric, n=10000, seed=0):
    """Mean of (B - A), its 95% paired-bootstrap CI, and a two-sided paired randomization p-value."""
    qids = sorted(set(per_a) & set(per_b))
    diff = np.array([per_b[q][metric] - per_a[q][metric] for q in qids])
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    null = np.abs((rng.choice([-1.0, 1.0], size=(n, len(diff))) * diff).mean(axis=1))
    p = float((np.sum(null >= abs(diff.mean()) - 1e-12) + 1) / (n + 1))
    return float(diff.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a dict {name: p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, adj = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
