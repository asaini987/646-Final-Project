# Hand-off format: pipeline outputs → scoring and analysis

Agree on this before the full run. The scoring and analysis scripts read exactly this.

## 1. Shared query IDs

Run once and put the three files in the shared Drive folder:

```bash
python make_query_ids.py        # seed 646
```

| File | Contents | Used for |
|---|---|---|
| `query_ids/test500.json` | 500 STaRK-Prime test qids | every system and every analysis |
| `query_ids/test100.json` | 100 of those 500 | B3 reranking and the 100-query comparison |
| `query_ids/val_check.json` | 3 validation qids | the end-to-end check before the full run |

Each file prints a 12-character fingerprint. Everyone checks they see the same fingerprints; if they differ, someone is using different IDs.

## 2. Pipeline output file (written by the parsing / linking / traversal half)

One file per run, `pipeline_outputs_test500.jsonl.gz` (or `.jsonl`), one JSON object per line, one line per qid in `test500.json`. Same format for the validation check (`pipeline_outputs_val.jsonl`).

```json
{"qid": 12345,
 "rewritten_query": "drugs that are small molecules taken orally",
 "eligible_ids": [101, 205, 9981],
 "fallback_reason": null,
 "path_lengths": [1],
 "anchors": [{"mention": "psoriasis", "type": "disease", "node_id": 777}],
 "parse": {"...": "raw parser JSON, optional"}}
```

| Field | Required | Meaning |
|---|---|---|
| `qid` | yes | STaRK query id (int) |
| `rewritten_query` | yes | the textual requirement T̂(q); `""` if none (the original query is then used) |
| `eligible_ids` | yes | C(q), every node id that survives traversal and intersection, **not truncated**; `null` when there is no candidate set |
| `fallback_reason` | yes | `null` if C(q) is used; otherwise one of `invalid_json`, `unresolved_anchor`, `unsupported_logic`, `empty_candidates`, `no_structure` |
| `path_lengths` | recommended | edges per constraint path, for breakdowns by path length |
| `anchors`, `parse` | optional | kept for debugging and for the oracle analyses |

Rules:
- When `fallback_reason` is set, every pipeline variant returns the dense (B2) ranking for that query. `eligible_ids` may still be given; it is then used only in the answer-loss analysis.
- `fallback_reason: null` with `eligible_ids: []` is read as `empty_candidates`, and with `eligible_ids: null` as `no_structure`.
- A qid missing from the file is scored as fallback `missing_output` and reported.
- Use the answer labels only for the oracle experiments, never to build `eligible_ids`.

## 3. What the scoring half produces from it

All on the same 500 qids (B3 comparison on the 100):

| Run | Query text | Candidates |
|---|---|---|
| B1 BM25 | original q | all entities |
| B2 dense | original q | all entities |
| Filter-only | original q | C(q) |
| Rewrite-only | T̂(q) | all entities |
| Full pipeline (DtV) | T̂(q) | C(q) |
| B3 rerank | B2 top 20 reranked by Qwen3-4B | 100-query subset |

All dense rankings use the same Qwen3-Embedding-0.6B vectors, instruction and truncation. A query with fewer than 100 eligible entities gets a shorter list; ineligible entities are never added.
