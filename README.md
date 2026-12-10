# STaRK-Prime Graph Candidate Generation

CS 646 final project. This repository generates graph-filtered candidate sets
for a fixed 500-query sample of the
[STaRK-Prime](https://huggingface.co/datasets/snap-stanford/stark) test split.

For each query, Qwen3-4B parses the query into a structured graph filter
(a target entity type plus one or more anchor-to-target paths) and a residual
text query. The filter is then executed against the Prime knowledge graph on
CPU to produce the set of eligible candidate entities. Benchmark labels are
never shown to the model.

## Repository contents

| File | Purpose |
| --- | --- |
| `stark_prime_graph_pipeline.ipynb` | The full pipeline: data download, query parsing, entity linking, graph traversal, and export. |
| `query_manifest.json` | The fixed evaluation sample: 500 Prime test query IDs and a 100-query subset used for reranking. Seed 0. |

## Requirements

- A Google account with Google Colab and Google Drive.
- A **T4 GPU runtime** for the query-parsing step. Qwen3-4B is loaded in 4-bit
  (NF4) with `bitsandbytes`.
The notebook installs its own dependencies in its first code cell:
`transformers>=4.51,<5`, `accelerate`, `bitsandbytes`, and `bm25s`. Colab
already provides `torch`, `numpy`, `scipy`, and `tqdm`.

## Running the experiments

1. Open `stark_prime_graph_pipeline.ipynb` in Colab
   (File > Open notebook > GitHub, or upload it).
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Upload `query_manifest.json` to the Colab working directory (`/content`)
   through the Files pane.
4. Run all cells in order. When prompted, authorize Google Drive.

The notebook runs these stages:

1. **Load the manifest.** Checks that it contains 500 unique Prime test IDs and
   a 100-ID reranker subset, then copies it into the Drive run folder.
2. **Download the data.** Fetches the Prime graph, query CSV, and test split
   from a pinned revision of the STaRK dataset
   (`88269e23e90587f99476c5dd74e235a0877e69be`) and verifies the graph archive's
   SHA-256 checksum.
3. **Build the graph context.** Builds the relation and type transition schema
   and the exact-name hints, including the actual first hops for up to three
   matched entities, which go into Qwen's prompt.
4. **Parse queries with Qwen3-4B.** Uses greedy decoding with a maximum of 512
   new tokens, in batches of 10. This is the only step that needs a GPU.
5. **Link entities and filter.** Links each anchor by exact typed name or alias,
   falling back to typed BM25. Then traverses the parsed paths to produce the
   eligible entity IDs. Queries that cannot be filtered get a fallback reason.
6. **Export the evaluator input.** Writes one compressed record per query.

### Resuming an interrupted run

Parsed batches are checkpointed to Drive under
`MyDrive/stark_prime_entity_context_run/parse_batches/`. If the runtime
disconnects, reconnect and run all cells again. Parsing resumes from the first
missing batch.

Once all 50 batches exist, the parsing cell skips loading the model, so you can
re-run the linking and export stages on a CPU-only runtime.

The run folder also stores `parser_config.json` with the model, prompt, and
decoding settings. If you change any of these settings, the notebook stops
instead of mixing outputs from two configurations. To start a fresh
configuration, delete or rename the run folder in Drive.

## Outputs

All outputs are written to `MyDrive/stark_prime_entity_context_run/`:

| File | Contents |
| --- | --- |
| `query_manifest.json` | Copy of the manifest used for the run. |
| `parser_config.json` | Model, prompt, and decoding settings for the run. |
| `parse_batches/batch_*.json` | Raw Qwen parses, 10 queries per file. |
| `prime_candidates_entity_context_500.jsonl` | Per-query candidates with detailed fallback reasons and linking diagnostics (up to five linked candidates per anchor). |
| `pipeline_outputs_test500_with_paths.jsonl.gz` | **Final evaluator input.** |

Each line of the final file looks like this:

```json
{
  "qid": 6175,
  "rewritten_query": "remaining topical requirements, or empty if unchanged",
  "eligible_ids": [123, 456],
  "fallback_reason": null,
  "path_lengths": [1, 2]
}
```

- `eligible_ids` is `null` when the graph filter could not be applied.
- `fallback_reason` is one of `null`, `invalid_json`, `unresolved_anchor`,
  `unsupported_logic`, `empty_candidates`, or `no_structure`.
- `path_lengths` lists the number of edges in each path Qwen proposed.

## Pipeline variants

The evaluator uses this file to compare three variants. Every variant falls
back to full-query dense retrieval when a query has no eligible candidate set.

- **Filter-only:** ranks the graph candidates using the original query.
- **Rewrite-only:** ranks the full corpus using the rewritten query.
- **Full pipeline:** ranks the graph candidates using the rewritten query.

The baselines and the reranker use the same 500 test IDs and the same 100-query
reranker subset from `query_manifest.json`.
