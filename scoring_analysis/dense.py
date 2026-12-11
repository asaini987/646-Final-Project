"""Qwen3-Embedding-0.6B: corpus embedding (sharded, resumable) and exact search,
over all candidates or over a restricted candidate set C(q).

B2, filter-only, rewrite-only and the full pipeline all go through this file,
so they share one encoder, one instruction template and one set of vectors.
"""
import os
# bm25s starts JAX on import, and JAX would otherwise reserve 75% of the GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import glob
import os

import numpy as np

MODEL = "Qwen/Qwen3-Embedding-0.6B"
TASK = {
    "prime": "Given a biomedical question, retrieve the knowledge-base entity that answers it",
    "mag": "Given a request for academic papers, retrieve the paper that satisfies it",
}


def query_prompt(dataset):
    # Qwen3-Embedding puts an instruction on queries only, never on documents.
    return f"Instruct: {TASK[dataset]}\nQuery: "


def _is_oom(e):
    s = str(e).lower()
    return "out of memory" in s or "alloc_failed" in s


class QwenEncoder:
    """Qwen3-Embedding-0.6B called directly through transformers, as on the model card:
    left padding, truncation at max_len tokens, last-token pooling, L2 normalization.
    fp16 on the GPU. A batch that runs out of GPU memory is split in half and retried."""

    def __init__(self, max_len=512):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        try:  # newer transformers call it `dtype`, older ones `torch_dtype`
            model = AutoModel.from_pretrained(MODEL, dtype=dtype, attn_implementation="sdpa")
        except TypeError:
            model = AutoModel.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation="sdpa")
        if self.device == "cuda":
            free, total = torch.cuda.mem_get_info()
            print(f"GPU free before loading the model: {free / 2**30:.1f} of {total / 2**30:.1f} GiB")
            if free < 4 * 2**30:
                raise SystemExit("STOP: another process is holding the GPU. In Colab: Runtime -> Restart "
                                 "session, run cells 1, 2 and 4, then this cell again.")
        self.model = model.to(self.device).eval()
        self.max_len = max_len
        self.dim = self.model.config.hidden_size
        print(f"embedding model: {next(self.model.parameters()).dtype} on {self.device}, "
              f"max_len={max_len} tokens, GPU memory used by the model "
              f"{self.gpu_used():.1f} GiB")

    def gpu_used(self):
        return self.torch.cuda.memory_allocated() / 2**30 if self.device == "cuda" else 0.0

    def _batch(self, texts):
        torch = self.torch
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_len,
                       return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model(**enc, use_cache=False)
            v = torch.nn.functional.normalize(out.last_hidden_state[:, -1].float(), p=2, dim=1)
            v = v.cpu().numpy()  # left padding: the last position is the last real token
        del enc, out
        return v

    def _safe(self, texts):
        oom = False
        try:
            return self._batch(texts)
        except Exception as e:
            if not _is_oom(e) or len(texts) == 1:
                raise
            oom = True  # retry outside the except block so the failed batch's memory is released
        if oom:
            self.torch.cuda.empty_cache()
            mid = len(texts) // 2
            print(f"GPU out of memory on {len(texts)} texts: splitting into {mid} + {len(texts) - mid}")
            return np.concatenate([self._safe(texts[:mid]), self._safe(texts[mid:])])

    def encode(self, texts, batch_size=16, prompt="", show_progress_bar=False, **_):
        from tqdm import tqdm

        batch_size = min(batch_size, 16)
        texts = [prompt + t for t in texts]
        order = np.argsort([-len(t) for t in texts], kind="stable")  # longest first, less padding
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        steps = list(range(0, len(texts), batch_size))
        bar = tqdm(steps, desc="batches", leave=False) if show_progress_bar else steps
        for n, i in enumerate(bar):
            idx = order[i:i + batch_size]
            out[idx] = self._safe([texts[j] for j in idx])
            if n % 200 == 0 and self.device == "cuda":
                self.torch.cuda.empty_cache()
                if show_progress_bar:
                    bar.set_postfix(gpu_GiB=f"{self.gpu_used():.1f}")
        return out


def load_model(max_len=512):
    return QwenEncoder(max_len)


def embed_corpus(model, texts_for, ids, out_dir, shard=20000, batch=32):
    """Embed node texts in shards; a shard that already exists is skipped (resume after timeout).
    texts_for(list_of_ids) -> list_of_texts."""
    from tqdm import tqdm

    os.makedirs(out_dir, exist_ok=True)
    np.save(f"{out_dir}/ids.npy", np.asarray(ids, dtype=np.int64))
    n_shards = (len(ids) + shard - 1) // shard
    for s in tqdm(range(n_shards), desc="corpus shards"):
        path = f"{out_dir}/shard_{s:05d}.npy"
        if os.path.exists(path):
            continue
        chunk = ids[s * shard:(s + 1) * shard]
        emb = model.encode(texts_for(chunk), batch_size=batch, show_progress_bar=True)
        np.save(path, np.asarray(emb, dtype=np.float16))


class DenseIndex:
    def __init__(self, emb_dir, dataset="prime", model=None):
        self.ids = np.load(f"{emb_dir}/ids.npy")
        shards = sorted(glob.glob(f"{emb_dir}/shard_*.npy"))
        self.emb = np.concatenate([np.load(p) for p in shards]).astype(np.float32)
        if len(self.emb) != len(self.ids):
            raise ValueError(f"{len(self.emb)} vectors for {len(self.ids)} ids: corpus embedding unfinished?")
        self.row = {int(i): r for r, i in enumerate(self.ids)}
        self.dataset = dataset
        self._model = model

    def encode(self, texts, batch=32):
        if self._model is None:
            self._model = load_model()
        vec = self._model.encode(list(texts), batch_size=batch, prompt=query_prompt(self.dataset))
        return np.asarray(vec, dtype=np.float32)

    def search(self, qvec, k=100, restrict=None):
        """Top-k (ids, scores) by cosine. restrict: iterable of node ids, or None for all candidates.
        Ties are broken by node id so runs are deterministic."""
        if restrict is None:
            rows = np.arange(len(self.ids))
        else:
            rows = np.fromiter((self.row[int(i)] for i in restrict if int(i) in self.row), dtype=np.int64)
        if len(rows) == 0 or k <= 0:
            return [], []
        sc = self.emb[rows] @ qvec
        k = min(k, len(rows))
        top = np.argpartition(-sc, k - 1)[:k] if k < len(rows) else np.arange(len(rows))
        ids = self.ids[rows[top]]
        order = np.lexsort((ids, -sc[top]))
        return [int(ids[o]) for o in order], [float(sc[top][o]) for o in order]

    def unknown(self, ids):
        """Node ids not in the candidate universe (should be none on Prime)."""
        return [int(i) for i in ids if int(i) not in self.row]
