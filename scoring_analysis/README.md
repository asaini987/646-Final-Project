# Text or Structure? Scoring and analysis (STaRK-Prime, CS 646 final project)

This folder is the scoring and analysis half of the project. It takes the graph pipeline's candidate file (from `stark_prime_graph_pipeline.ipynb`) and produces every result in the report:

- **Five systems on 500 STaRK-Prime test queries:** BM25, dense retrieval (Qwen3-Embedding-0.6B), filter-only, rewrite-only, and the full pipeline (DtV)
- **Qwen3-4B listwise reranking** of the dense top 20 on a fixed 100-query subset, with all systems compared on those same 100
- **Significance:** paired bootstrap 95% CIs, randomization tests, Holm correction
- **Analysis:** fallbacks, answer loss, relational/textual error attribution (RQ1, per path length), and the ranking oracle (RQ3)

The query set is the graph pipeline's seed-0 manifest (`query_manifest.json`): 500 test queries (fingerprint `525e29a973c3`) and its 100-query reranking subset (fingerprint `2c77c43720eb`).

## Requirements

Google Colab (or Kaggle) with a T4 GPU and Google Drive. All steps are cells in `prime_final_colab.ipynb`.

```bash
pip install -r requirements.txt
```

On Colab, use the notebook's install cell instead. It installs `stark-qa` without its unused heavy dependencies, adds two small placeholder modules, and keeps JAX on the CPU. JAX is started by `bm25s`; left alone it reserves 75% of the GPU.

## Inputs (put them in the working folder)

| File | From |
|---|---|
| `query_manifest.json` | graph pipeline: 500 test qids + 100-qid reranking subset |
| `pipeline_outputs_test500_with_paths.jsonl.gz` | graph pipeline: per query `query_id`, `rewritten_query`, `eligible_entity_ids`, `fallback_reason`, `path_lengths` |

The scripts read the pipeline's field names directly (`query_id`, `eligible_entity_ids`, `empty_candidate_set`) as well as the names in `INTERFACE.md`. A query with a fallback reason gets the dense ranking in every pipeline variant.

## Reproduction commands, in order

```bash
# 1. Fix the query set from the manifest (writes query_ids/test500.json, test100.json, check3.json)
python import_manifest.py --manifest query_manifest.json \
  --pipeline_out pipeline_outputs_test500_with_paths.jsonl.gz

# 2. Corpus embeddings for all 129,375 Prime entities (T4, about 30 min; rerun to resume after a timeout)
python b2_dense.py --embed_only

# 3. Baselines on the 500
python b1_bm25.py --qids query_ids/test500.json
python b2_dense.py --qids query_ids/test500.json

# 4. End-to-end check on 3 queries (2 with candidates, 1 fallback) before the full run
python check_one.py --split test --qids query_ids/check3.json \
  --pipeline_out pipeline_outputs_test500_with_paths.jsonl.gz

# 5. Filter-only, rewrite-only and the full pipeline on the 500
python pipeline_rank.py --qids query_ids/test500.json \
  --pipeline_out pipeline_outputs_test500_with_paths.jsonl.gz \
  --dense_run runs/prime/b2_dense_norel.jsonl

# 6. Qwen3-4B reranking of the dense top 20 on the 100 (T4, about 30 min; resumable)
python b3_rerank.py --qids query_ids/test100.json --dense_run runs/prime/b2_dense_norel.jsonl

# 7. Scores and significance: all systems on the 500 (vs dense), and on the 100 (vs reranking)
python evaluate.py --qids query_ids/test500.json --base runs/prime/b2_dense_norel.jsonl \
  --runs runs/prime/b1_bm25_norel.jsonl runs/prime/filter_only.jsonl \
         runs/prime/rewrite_only.jsonl runs/prime/dtv.jsonl --out results/test500.json
python evaluate.py --qids query_ids/test100.json --base runs/prime/b3_rerank.jsonl \
  --runs runs/prime/b1_bm25_norel.jsonl runs/prime/b2_dense_norel.jsonl runs/prime/filter_only.jsonl \
         runs/prime/rewrite_only.jsonl runs/prime/dtv.jsonl --out results/test100.json

# 8. Analysis: sanity checks, fallbacks, answer loss, RQ1 attribution per path length, RQ3 ranking oracle
python analysis.py --qids query_ids/test500.json --qids_small query_ids/test100.json \
  --pipeline_out pipeline_outputs_test500_with_paths.jsonl.gz \
  --b1 runs/prime/b1_bm25_norel.jsonl --b2 runs/prime/b2_dense_norel.jsonl \
  --b3 runs/prime/b3_rerank.jsonl --dtv runs/prime/dtv.jsonl
```

Step 8 must report both sanity checks as `True` before results are used: B3's Recall@20 equals B2's on every reranked query, and our BM25 Hit@1 is near the published 16.7 (ours: 15.8).

## Outputs

| Folder | Contents |
|---|---|
| `query_ids/` | the shared query sets with fingerprints |
| `runs/prime/` | top-100 ranking per query per system (`*.jsonl`), with settings and timing (`*.meta.json`) |
| `results/` | `test500.json`, `test100.json`: means, per-query scores, CIs, p-values (raw and Holm) |
| `analysis/` | `fallbacks.csv`, `answer_loss.csv`, `attribution.csv`, `attribution_top5.csv`, `ranking_oracle.csv`, `per_query.csv`, `summary.json` |

Not included, because they're large and rebuilt by the commands above: `data/` (STaRK download), `emb/` (corpus embeddings), `bm25_index/`.

## Settings

| Component | Setting |
|---|---|
| Data | `stark-qa` 1.1.0, STaRK-Prime test split; candidates = all 129,375 entities |
| Entity text | `skb.get_doc_info(id, compact=True)`, without relations; same text for every system |
| B1 BM25 | `bm25s`, k1=1.5, b=0.75, English stopwords |
| Dense | Qwen/Qwen3-Embedding-0.6B via `transformers`, fp16, max 512 tokens (text pre-cut at 4,000 chars), last-token pooling, L2-normalized, exact inner product; instruction on queries only |
| Filter-only / rewrite-only / DtV | same encoder and vectors as dense; ranking restricted to C(q) and/or the rewritten query; shorter lists are never padded with ineligible entities |
| B3 rerank | Qwen/Qwen3-4B, 4-bit NF4, thinking off, greedy, max 160 new tokens, 600 chars per candidate; ranks 21-100 keep the dense order |
| Metrics | Hit@1, Hit@5, Recall@20, MRR (over the top 100) |
| Significance | paired bootstrap (10,000 resamples, seed 0), two-sided paired randomization test, Holm correction within each metric |

## Files

| File | Does |
|---|---|
| `import_manifest.py` | turns the graph pipeline's manifest into `query_ids/` files |
| `make_query_ids.py` | (alternative) draws a fresh random query set |
| `common.py` | data loading, run files, pipeline-file reader, metrics, paired tests, Holm |
| `dense.py` | Qwen3-Embedding corpus embedding (sharded, resumable) and exact search over all entities or C(q) |
| `b1_bm25.py`, `b2_dense.py` | baselines |
| `pipeline_rank.py` | filter-only, rewrite-only, full pipeline |
| `b3_rerank.py` | Qwen3-4B reranking |
| `evaluate.py` | metrics and significance tests |
| `analysis.py` | sanity checks, fallbacks, answer loss, RQ1, RQ3 |
| `check_one.py` | prints every system's ranks for a few queries |
| `stats.py` | dataset and sample statistics |
| `INTERFACE.md` | the hand-off format between the two halves |
| `prime_final_colab.ipynb` | Colab notebook running all of the above |
