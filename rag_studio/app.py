"""
RAG Studio — a dissected, observable RAG pipeline.

Backend for the M2 "Build Your First RAG" + "Mini Use Cases" material.
The engine is the same shape as the course's RAGEngine:

    documents -> chunk_text(max_words, overlap) -> TfidfVectorizer -> in-memory
    vector store -> cosine similarity top-K -> augmented prompt -> Claude

...but every stage is instrumented and streamed live to the browser (SSE),
so you can watch ingestion, chunking, embedding, vector storage and indexing
happen, with real timings and statistics.

Run:  .venv/bin/python app.py   ->  http://127.0.0.1:5050
"""

from __future__ import annotations

import html
import io
import json
import math
import os
import re
import shutil
import urllib.error as urllib_error
import threading
import time
import uuid
from collections import Counter
from html.parser import HTMLParser

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from presets import PRESETS
import generation as G

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")


def load_env_file(path=ENV_PATH):
    """Read KEY=value lines from .env (no extra dependency). Real environment variables win."""
    if not os.path.isfile(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


def save_env_value(key, value, path=ENV_PATH):
    """Set (or remove, when value is empty) one KEY in .env, keeping the other lines."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.isfile(path) else []
    lines = [l for l in lines if not l.strip().startswith(key + "=")]
    if value:
        lines.append(f"{key}={value}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    try:
        os.chmod(path, 0o600)  # readable by this user only (no-op on Windows)
    except OSError:
        pass


load_env_file()
MODEL = os.environ.get("RAG_MODEL", "claude-opus-5-5")
MAX_UPLOAD_MB = 25

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

LOCK = threading.RLock()

GEN_DEFAULTS = {
    # augmentation
    "template": "grounded", "custom_template": "", "context_order": "relevance",
    "max_context_tokens": 1500, "dedupe": True, "filter_threshold": True, "show_doc_names": False,
    "no_context_guard": True,     # abstain without calling the model when no source survives
    # generation
    "provider": "auto",            # auto | claude | ollama | extractive
    "claude_model": MODEL if MODEL in G.CLAUDE_MODELS else "claude-opus-5-5",
    "ollama_model": "", "max_tokens": 1024, "effort": "low",
}
SECRETS = {"claude_api_key": ""}   # held in memory only, never returned to the browser

DEFAULT_CONFIG = {
    "strategy": "fixed",          # fixed | sentence | paragraph
    "max_words": 80,
    "overlap": 15,
    "top_k": 3,
    "stop_words": True,
    "ngram_max": 1,
    "sublinear_tf": False,
    "nprobe": 2,
    "embedder": "word",           # word (course TF-IDF) | char (char_wb 3-5 n-grams)
    "persona": "a helpful support assistant",
    "speed": "normal",            # instant | fast | normal | slow
    "threshold": 0.10,
}

STATE = {
    "docs": [],          # list of dicts (id, name, kind, text, meta...)
    "config": dict(DEFAULT_CONFIG),
    "index": None,       # built index (dict)
    "eval_set": [],      # [{q, doc_name}]
    "queries": {},       # qid -> {prompt, retrieved, ...}
    "query_log": [],     # latency history
    "preset": None,
    "version": 0,
    "gen": None,         # augmentation + generation settings (see GEN_DEFAULTS)
}

DOC_COLORS = ["#22d3ee", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#60a5fa",
              "#fb923c", "#4ade80", "#e879f9", "#f87171", "#2dd4bf", "#facc15"]


# ----------------------------------------------------------------------------
# Parsing (document loaders)
# ----------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        if tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def parse_file(name: str, raw: bytes) -> dict:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else "txt"
    t0 = time.perf_counter()
    pages = 1
    loader = "text"
    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        texts = [(p.extract_text() or "") for p in reader.pages]
        pages = len(texts)
        text = "\n\n".join(texts)
        loader = "pypdf.PdfReader"
    elif ext == "docx":
        import docx
        d = docx.Document(io.BytesIO(raw))
        text = "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
        loader = "python-docx"
    elif ext in ("html", "htm"):
        p = _TextExtractor()
        p.feed(raw.decode("utf-8", errors="replace"))
        text = html.unescape("".join(p.parts))
        loader = "html.parser"
    else:
        text = raw.decode("utf-8", errors="replace")
        loader = {"md": "markdown", "csv": "csv-as-text", "json": "json-as-text"}.get(ext, "plain-text")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    parse_ms = (time.perf_counter() - t0) * 1000
    return {"text": text, "pages": pages, "kind": ext, "loader": loader,
            "parse_ms": round(parse_ms, 2), "bytes": len(raw)}


def make_doc(name, text, kind="txt", pages=1, loader="inline", parse_ms=0.0, nbytes=None):
    words = text.split()
    return {
        "id": uuid.uuid4().hex[:8],
        "name": name,
        "kind": kind,
        "loader": loader,
        "text": text,
        "pages": pages,
        "chars": len(text),
        "words": len(words),
        "bytes": nbytes if nbytes is not None else len(text.encode("utf-8")),
        "parse_ms": parse_ms,
        "est_tokens": max(1, len(text) // 4),
        "added": time.time(),
    }


# ----------------------------------------------------------------------------
# Chunking strategies
# ----------------------------------------------------------------------------
def chunk_fixed(text, max_words=80, overlap=15):
    """Exactly the course's chunk_text(): word windows with overlap."""
    words = text.split()
    if len(words) <= max_words:
        return [(text if words else "", 0, len(words), 0)]
    out, start = [], 0
    step = max(1, max_words - overlap)
    while start < len(words):
        end = min(start + max_words, len(words))
        ov = overlap if start > 0 else 0
        out.append((" ".join(words[start:end]), start, end, min(ov, end - start)))
        if end >= len(words):
            break
        start += step
    return out


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def chunk_sentence(text, max_words=80, overlap=15):
    """Pack whole sentences up to max_words; carry trailing sentences as overlap."""
    sents = [s.strip() for s in _SENT.split(re.sub(r"\s+", " ", text)) if s.strip()]
    positions, word_pos = [], 0
    for s in sents:
        positions.append((word_pos, len(s.split())))
        word_pos += len(s.split())
    out, i = [], 0
    while i < len(sents):
        cur, count, j = [], 0, i
        while j < len(sents) and (count + positions[j][1] <= max_words or not cur):
            cur.append(sents[j])
            count += positions[j][1]
            j += 1
        start = positions[i][0]
        out.append((" ".join(cur), start, start + count, 0))
        if j >= len(sents):
            break
        # step back whole sentences (up to `overlap` words) so they repeat in the next chunk
        back, ov = j, 0
        while back - 1 > i and ov + positions[back - 1][1] <= overlap:
            back -= 1
            ov += positions[back][1]
        i = back
    # overlap = words shared with the previous chunk's range
    fixed, prev_end = [], None
    for t, s, e, _ in out:
        fixed.append((t, s, e, max(0, prev_end - s) if prev_end is not None else 0))
        prev_end = e
    return fixed


def chunk_paragraph(text, max_words=80, overlap=15):
    """Structure-aware: split on blank lines / headings, merge small paragraphs,
    fall back to fixed windows for paragraphs that are too long (recursive)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=#)", text) if p.strip()]
    out, buf, buf_words, pos, buf_start = [], [], 0, 0, 0
    for p in paras:
        n = len(p.split())
        if n > max_words:
            if buf:
                out.append((" ".join(buf), buf_start, buf_start + buf_words, 0))
                buf, buf_words = [], 0
            for t, s, e, ov in chunk_fixed(p, max_words, overlap):
                out.append((t, pos + s, pos + e, ov))
        else:
            if buf and buf_words + n > max_words:
                out.append((" ".join(buf), buf_start, buf_start + buf_words, 0))
                buf, buf_words = [], 0
            if not buf:
                buf_start = pos
            buf.append(p)
            buf_words += n
        pos += n
    if buf:
        out.append((" ".join(buf), buf_start, buf_start + buf_words, 0))
    return out or [(text, 0, len(text.split()), 0)]


CHUNKERS = {"fixed": chunk_fixed, "sentence": chunk_sentence, "paragraph": chunk_paragraph}


# ----------------------------------------------------------------------------
# Math helpers
# ----------------------------------------------------------------------------
def kmeans_cosine(X, k, iters=15, seed=7):
    """Spherical k-means on L2-normalised rows (an IVF coarse quantiser)."""
    n = X.shape[0]
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    # k-means++ init
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        sims = np.max(X @ np.array(centers).T, axis=1)
        d = np.clip(1 - sims, 1e-9, None)
        probs = d / d.sum()
        centers.append(X[rng.choice(n, p=probs)])
    C = np.array(centers)
    assign = np.zeros(n, dtype=int)
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1)
        for c in range(k):
            members = X[assign == c]
            if len(members):
                v = members.mean(axis=0)
                nv = np.linalg.norm(v)
                C[c] = v / nv if nv > 0 else v
    return C, assign


def tokenize_preview(text):
    return [w for w in re.findall(r"(?u)\b\w\w+\b", text.lower())]


# ----------------------------------------------------------------------------
# Indexing (streamed)
# ----------------------------------------------------------------------------
# config keys that change the index (others are query-time knobs)
INDEX_KEYS = ("strategy", "max_words", "overlap", "stop_words", "ngram_max", "sublinear_tf", "embedder")

SPEED_DELAY = {"instant": 0.0, "fast": 0.012, "normal": 0.045, "slow": 0.14}


def sse(obj):
    return f"data: {json.dumps(obj, default=float)}\n\n"


def run_indexing():
    """Generator: builds the index and yields SSE events for every step."""
    with LOCK:
        docs = [dict(d) for d in STATE["docs"]]
        cfg = dict(STATE["config"])
    delay = SPEED_DELAY.get(cfg.get("speed", "normal"), 0.045)
    t_all = time.perf_counter()
    timings = {}

    slept = [0.0]  # replay delay is excluded from every reported timing

    def pause(mult=1.0):
        if delay:
            t = time.perf_counter()
            time.sleep(delay * mult)
            slept[0] += time.perf_counter() - t

    def since(t0, s0):
        """compute-only ms since t0 (wall time minus replay sleeps)."""
        return (time.perf_counter() - t0 - (slept[0] - s0)) * 1000

    if not docs:
        yield sse({"type": "error", "message": "No documents loaded. Upload files or pick a preset."})
        return

    yield sse({"type": "start", "docs": len(docs), "config": cfg})

    # ---- Stage 1: ingest ---------------------------------------------------
    yield sse({"type": "stage", "stage": "ingest", "status": "running"})
    t0, s0 = time.perf_counter(), slept[0]
    for i, d in enumerate(docs):
        d["color"] = DOC_COLORS[i % len(DOC_COLORS)]
        yield sse({"type": "ingest", "doc": {k: d[k] for k in
                   ("id", "name", "kind", "loader", "pages", "chars", "words", "bytes", "parse_ms", "est_tokens", "color")}})
        pause(3)
    timings["ingest"] = since(t0, s0) + sum(d["parse_ms"] for d in docs)
    yield sse({"type": "stage", "stage": "ingest", "status": "done", "ms": timings["ingest"],
               "metric": f"{len(docs)} docs · {sum(d['words'] for d in docs):,} words"})

    # ---- Stage 2: chunk ----------------------------------------------------
    yield sse({"type": "stage", "stage": "chunk", "status": "running"})
    chunker = CHUNKERS.get(cfg["strategy"], chunk_fixed)
    chunks = []
    t0 = time.perf_counter()
    compute_ms = 0.0
    for d in docs:
        tc = time.perf_counter()
        pieces = chunker(d["text"], int(cfg["max_words"]), int(cfg["overlap"]))
        compute_ms += (time.perf_counter() - tc) * 1000
        for j, (t, s, e, ov) in enumerate(pieces):
            if not t.strip():
                continue
            c = {"id": len(chunks), "doc_id": d["id"], "doc": d["name"], "color": d["color"],
                 "ord": j, "text": t, "words": len(t.split()), "chars": len(t),
                 "start": s, "end": e, "overlap": ov, "est_tokens": max(1, len(t) // 4)}
            chunks.append(c)
            yield sse({"type": "chunk", "chunk": c})
            pause(0.6)
    timings["chunk"] = compute_ms
    wc = [c["words"] for c in chunks]
    chunk_stats = {
        "count": len(chunks),
        "mean_words": float(np.mean(wc)) if wc else 0,
        "min_words": int(min(wc)) if wc else 0,
        "max_words": int(max(wc)) if wc else 0,
        "std_words": float(np.std(wc)) if wc else 0,
        "overlap_words_total": int(sum(c["overlap"] for c in chunks)),
        "redundancy_pct": (100.0 * sum(c["overlap"] for c in chunks) / max(1, sum(wc))),
        "est_tokens": int(sum(c["est_tokens"] for c in chunks)),
        "per_doc": dict(Counter(c["doc"] for c in chunks)),
    }
    yield sse({"type": "stage", "stage": "chunk", "status": "done", "ms": timings["chunk"],
               "metric": f"{len(chunks)} chunks · avg {chunk_stats['mean_words']:.0f} words", "stats": chunk_stats})

    # ---- Stage 3: embed ----------------------------------------------------
    yield sse({"type": "stage", "stage": "embed", "status": "running"})
    texts = [c["text"] for c in chunks]
    if cfg.get("embedder") == "char":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
    else:
        vec = TfidfVectorizer(stop_words="english" if cfg["stop_words"] else None,
                              ngram_range=(1, int(cfg["ngram_max"])),
                              sublinear_tf=bool(cfg["sublinear_tf"]))
    t0 = time.perf_counter()
    try:
        M = vec.fit_transform(texts).tocsr()
    except ValueError as e:  # empty vocabulary
        yield sse({"type": "error", "message": f"Embedding failed: {e}"})
        return
    timings["embed"] = (time.perf_counter() - t0) * 1000
    vocab = vec.get_feature_names_out()
    idf = vec.idf_
    n, V = M.shape
    yield sse({"type": "embed_fit", "vocab_size": int(V), "shape": [int(n), int(V)], "nnz": int(M.nnz),
               "sparsity": 1 - M.nnz / max(1, n * V), "ms": timings["embed"]})
    pause(4)
    df = np.diff(M.tocsc().indptr)
    vectors_meta = []
    for i in range(n):
        row = M.getrow(i)
        idx, data = row.indices, row.data
        order = np.argsort(-data)[:8]
        top = [[str(vocab[idx[o]]), round(float(data[o]), 4)] for o in order]
        meta = {"id": i, "nnz": int(len(idx)), "norm": round(float(np.sqrt((data ** 2).sum())), 4), "top": top}
        vectors_meta.append(meta)
        yield sse({"type": "vector", "vector": meta})
        pause(0.5)
    top_idf = np.argsort(-idf)[:15]
    low_idf = np.argsort(idf)[:15]
    embed_stats = {
        "vocab_size": int(V), "dims": int(V), "nnz": int(M.nnz),
        "avg_nnz": float(M.nnz / max(1, n)), "sparsity": float(1 - M.nnz / max(1, n * V)),
        "rare_terms": [[str(vocab[i]), round(float(idf[i]), 3), int(df[i])] for i in top_idf],
        "common_terms": [[str(vocab[i]), round(float(idf[i]), 3), int(df[i])] for i in low_idf],
        "embedder": ("TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), sublinear_tf=True)"
                     if cfg.get("embedder") == "char" else
                     f"TfidfVectorizer(stop_words={'english' if cfg['stop_words'] else None}, ngram_range=(1,{cfg['ngram_max']}))"),
    }
    yield sse({"type": "stage", "stage": "embed", "status": "done", "ms": timings["embed"],
               "metric": f"{n}×{V:,} matrix · {embed_stats['sparsity']*100:.1f}% sparse", "stats": embed_stats})

    # ---- Stage 4: vector store --------------------------------------------
    yield sse({"type": "stage", "stage": "store", "status": "running"})
    t0, s0 = time.perf_counter(), slept[0]
    store = []
    for i, c in enumerate(chunks):
        rec = {"id": f"vec_{i:05d}", "chunk_id": i, "doc": c["doc"], "dims": int(V),
               "nnz": vectors_meta[i]["nnz"], "bytes_sparse": vectors_meta[i]["nnz"] * 12,
               "bytes_dense": int(V) * 4, "metadata": {"doc_id": c["doc_id"], "ord": c["ord"], "words": c["words"]}}
        store.append(rec)
        yield sse({"type": "store", "record": rec})
        pause(0.35)
    dense_bytes = int(n) * int(V) * 4
    sparse_bytes = int(M.data.nbytes + M.indices.nbytes + M.indptr.nbytes)
    timings["store"] = since(t0, s0)
    store_stats = {"records": len(store), "dense_bytes": dense_bytes, "sparse_bytes": sparse_bytes,
                   "compression": dense_bytes / max(1, sparse_bytes),
                   "text_bytes": int(sum(len(c["text"].encode()) for c in chunks))}
    yield sse({"type": "stage", "stage": "store", "status": "done", "ms": timings["store"],
               "metric": f"{len(store)} vectors · {sparse_bytes/1024:.1f} KB (CSR)", "stats": store_stats})

    # ---- Stage 5: index ----------------------------------------------------
    yield sse({"type": "stage", "stage": "index", "status": "running"})
    t0, s0 = time.perf_counter(), slept[0]
    # 5a inverted index (term -> postings), straight from the CSC matrix
    csc = M.tocsc()
    postings_len = np.diff(csc.indptr)
    t_inv = (time.perf_counter() - t0) * 1000
    yield sse({"type": "index_part", "part": "inverted", "ms": t_inv, "terms": int(V),
               "avg_postings": float(postings_len.mean()) if V else 0,
               "max_postings": int(postings_len.max()) if V else 0})
    pause(5)
    # 5b IVF coarse quantiser (k-means over normalised vectors)
    t1 = time.perf_counter()
    X = M.toarray().astype(np.float32)
    nlist = int(max(1, min(16, round(math.sqrt(n)))))
    C, assign = kmeans_cosine(X, nlist)
    t_ivf = (time.perf_counter() - t1) * 1000
    sizes = [int((assign == c).sum()) for c in range(len(C))]
    cluster_terms = []
    for c in range(len(C)):
        top = np.argsort(-C[c])[:4]
        cluster_terms.append([str(vocab[t]) for t in top if C[c][t] > 0])
    yield sse({"type": "index_part", "part": "ivf", "ms": t_ivf, "nlist": len(C), "sizes": sizes,
               "labels": cluster_terms})
    pause(5)
    # 5c 2-D projection (PCA via SVD) for the vector-space map
    t2 = time.perf_counter()
    mu = X.mean(axis=0)
    Xc = X - mu
    if n >= 2:
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        comps = Vt[:2] if Vt.shape[0] >= 2 else np.vstack([Vt[:1], np.zeros_like(Vt[:1])])
        var = (S ** 2) / max(1e-12, (S ** 2).sum())
        explained = [float(var[0]), float(var[1]) if len(var) > 1 else 0.0]
    else:
        comps = np.zeros((2, V), dtype=np.float32)
        explained = [0.0, 0.0]
    P = Xc @ comps.T
    t_pca = (time.perf_counter() - t2) * 1000
    points = [{"id": i, "x": float(P[i, 0]), "y": float(P[i, 1]), "cluster": int(assign[i]),
               "doc": chunks[i]["doc"], "color": chunks[i]["color"]} for i in range(n)]
    for p in points:
        yield sse({"type": "point", "point": p})
        pause(0.25)
    # 5d chunk-chunk similarity (for heatmap; capped)
    sim_n = min(n, 80)
    S = (X[:sim_n] @ X[:sim_n].T)
    timings["index"] = since(t0, s0)
    index_stats = {
        "type": "Flat (exact cosine) + IVF (k-means coarse quantiser) + inverted postings",
        "nlist": len(C), "cluster_sizes": sizes, "cluster_labels": cluster_terms,
        "inverted_terms": int(V), "avg_postings": float(postings_len.mean()) if V else 0,
        "pca_explained": explained, "ms_inverted": t_inv, "ms_ivf": t_ivf, "ms_pca": t_pca,
    }
    yield sse({"type": "similarity", "n": sim_n, "matrix": np.round(S, 3).tolist()})
    yield sse({"type": "stage", "stage": "index", "status": "done", "ms": timings["index"],
               "metric": f"IVF nlist={len(C)} · {V:,} postings lists", "stats": index_stats})

    total_ms = (time.perf_counter() - t_all) * 1000
    with LOCK:
        STATE["index"] = {
            "chunks": chunks, "vectorizer": vec, "M": M, "X": X, "C": C, "assign": assign,
            "mu": mu, "comps": comps, "points": points, "vocab": vocab, "idf": idf,
            "csc": csc, "timings": timings, "chunk_stats": chunk_stats, "embed_stats": embed_stats,
            "store_stats": store_stats, "index_stats": index_stats, "store": store,
            "vectors_meta": vectors_meta, "config": cfg, "built_at": time.time(),
            "doc_colors": {d["name"]: d["color"] for d in docs},
            "similarity": np.round(S, 3).tolist(),
        }
        STATE["version"] += 1
    yield sse({"type": "done", "timings": timings, "wall_ms": total_ms, "replay_ms": slept[0] * 1000,
               "summary": {"docs": len(docs), "chunks": n, "vocab": int(V), "nnz": int(M.nnz)}})


# ----------------------------------------------------------------------------
# Query time
# ----------------------------------------------------------------------------
def build_prompt(persona, query, retrieved):
    """Same grounding prompt as the course's RAGEngine.ask()."""
    context = "\n\n".join(f"[Source {i+1}]: {r['text']}" for i, r in enumerate(retrieved))
    return f"""You are {persona}. Answer using ONLY the context below.
If the answer isn't in the context, say you don't have that information.
Cite sources like [Source 1] where relevant.

Context:
{context}

Question: {query}
Answer:"""


def retrieve(idx, query, top_k, nprobe):
    vec = idx["vectorizer"]
    timings = {}
    t0 = time.perf_counter()
    qv = vec.transform([query])
    timings["embed_query"] = (time.perf_counter() - t0) * 1000
    q = qv.toarray().astype(np.float32)[0]

    # Flat exact search (the course's cosine_similarity over all chunks)
    t0 = time.perf_counter()
    sims = idx["X"] @ q  # rows are L2-normalised, q too -> cosine
    order = np.argsort(-sims)
    timings["search_flat"] = (time.perf_counter() - t0) * 1000

    # IVF approximate search: probe nearest centroids only
    t0 = time.perf_counter()
    csims = idx["C"] @ q
    probe = list(np.argsort(-csims)[:max(1, nprobe)])
    cand = np.where(np.isin(idx["assign"], probe))[0]
    ivf_order = cand[np.argsort(-sims[cand])] if len(cand) else np.array([], dtype=int)
    timings["search_ivf"] = (time.perf_counter() - t0) * 1000

    top = order[:top_k]
    flat_set = set(int(i) for i in top)
    ivf_top = [int(i) for i in ivf_order[:top_k]]
    ivf_recall = len(flat_set & set(ivf_top)) / max(1, len(flat_set))

    # query vector terms + OOV words
    vocab = idx["vocab"]
    nz = np.nonzero(q)[0]
    q_terms = sorted([[str(vocab[i]), round(float(q[i]), 4)] for i in nz], key=lambda x: -x[1])
    known = set(vocab.tolist())
    stop = ENGLISH_STOP_WORDS if idx["config"]["stop_words"] else set()
    oov = ([w for w in dict.fromkeys(tokenize_preview(query)) if w not in known and w not in stop]
           if idx["config"].get("embedder") != "char" else [])

    proj = ((q - idx["mu"]) @ idx["comps"].T).tolist()
    return {
        "order": order, "sims": sims, "top": top, "timings": timings,
        "ivf": {"probe": [int(p) for p in probe], "candidates": int(len(cand)), "total": int(len(sims)),
                "top": ivf_top, "recall_vs_flat": ivf_recall,
                "centroid_sims": [round(float(s), 4) for s in csims]},
        "q_terms": q_terms, "oov": oov, "q_nnz": int(len(nz)), "proj": proj,
    }


@app.post("/api/query")
def api_query():
    body = request.get_json(force=True)
    query = (body.get("q") or "").strip()
    with LOCK:
        idx = STATE["index"]
        cfg = dict(STATE["config"])
    if not idx:
        return jsonify({"error": "Index not built yet. Run indexing first."}), 400
    if not query:
        return jsonify({"error": "Empty question."}), 400
    top_k = int(body.get("top_k") or cfg["top_k"])
    top_k = max(1, min(top_k, len(idx["chunks"])))
    r = retrieve(idx, query, top_k, int(cfg["nprobe"]))

    q_words = set(w for w in tokenize_preview(query))
    retrieved = []
    for rank, i in enumerate(r["top"]):
        c = idx["chunks"][int(i)]
        cw = set(tokenize_preview(c["text"]))
        matched = sorted((cw & q_words) - set(ENGLISH_STOP_WORDS))
        retrieved.append({"rank": rank + 1, "chunk_id": int(i), "doc": c["doc"], "doc_id": c["doc_id"],
                          "start": c["start"], "end": c["end"], "color": c["color"],
                          "score": round(float(r["sims"][i]), 4), "text": c["text"], "matched": matched,
                          "above_threshold": bool(r["sims"][i] >= cfg["threshold"])})

    gcfg = gen_settings()
    aug = G.augment(query, retrieved, {**gcfg, "persona": cfg["persona"], "threshold": cfg["threshold"]})
    prompt, augment_ms = aug["prompt"], aug["ms"]

    all_scores = [{"id": int(i), "score": round(float(r["sims"][i]), 4), "doc": idx["chunks"][int(i)]["doc"],
                   "color": idx["chunks"][int(i)]["color"]} for i in r["order"]]
    qid = uuid.uuid4().hex[:10]
    rec = {"qid": qid, "q": query, "prompt": prompt, "retrieved": retrieved, "persona": cfg["persona"],
           "sources": aug["sources"],
           "timings": {**r["timings"], "augment": augment_ms}, "created": time.time()}
    with LOCK:
        STATE["queries"][qid] = rec
        if len(STATE["queries"]) > 200:
            for k in list(STATE["queries"])[:50]:
                STATE["queries"].pop(k, None)

    best = all_scores[0]["score"] if all_scores else 0
    return jsonify({
        "qid": qid, "q": query, "top_k": top_k, "retrieved": retrieved, "all_scores": all_scores,
        "timings": rec["timings"], "ivf": r["ivf"], "q_terms": r["q_terms"], "oov": r["oov"],
        "q_nnz": r["q_nnz"], "proj": r["proj"], "prompt": prompt, "augment": aug,
        "prompt_chars": len(prompt), "prompt_tokens_est": len(prompt) // 4,
        "context_tokens_est": sum(len(x["text"]) for x in retrieved) // 4,
        "threshold": cfg["threshold"],
        "diagnosis": ("weak-retrieval" if best < cfg["threshold"] else "ok"),
        "score_stats": {
            "max": best,
            "mean": float(np.mean([s["score"] for s in all_scores])) if all_scores else 0,
            "nonzero": int(sum(1 for s in all_scores if s["score"] > 0)),
        },
    })


def extractive_answer(query, retrieved, threshold):
    """Offline fallback 'generator': picks the best-matching sentences from the
    retrieved chunks and cites them. Used when no Claude credentials exist."""
    if not retrieved or retrieved[0]["score"] < threshold:
        return "I don't have that information in the indexed documents."
    stem = lambda w: w[:5]  # crude stemming: returns ~ return, refunds ~ refund
    q = {stem(w) for w in tokenize_preview(query) if w not in ENGLISH_STOP_WORDS}
    scored = []
    for r in retrieved:
        if r["score"] < threshold:
            continue
        for s in re.split(r"(?<=[.!?])\s+|\n+|(?<=[a-z])\s+(?=Q\s)", r["text"]):
            s = s.strip(" \"',")
            toks = tokenize_preview(s)
            if s.endswith("?") or not 5 <= len(toks) <= 60 or sum(ch in "=()[]{}" for ch in s) > 3:
                continue  # skip fragments and code-like lines
            words = {stem(w) for w in toks}
            overlap = len(words & q)
            if overlap:
                scored.append((overlap / math.sqrt(len(toks)) + r["score"], s, r["rank"]))
    if not scored:
        return "I don't have that information in the indexed documents."
    scored.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for _, s, rank in scored:
        if not any(s in x or x in s for x in seen):
            picked.append(f"{s} [Source {rank}]")
            seen.add(s)
        if len(picked) == 2:
            break
    return " ".join(picked)


def gen_settings():
    with LOCK:
        if STATE["gen"] is None:
            STATE["gen"] = dict(GEN_DEFAULTS)
        return dict(STATE["gen"])


def claude_available():
    if SECRETS["claude_api_key"] or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return os.path.isdir(os.path.expanduser("~/.config/anthropic"))  # `ant auth login` profile


def pick_provider(g, ollama):
    """Resolve 'auto': Claude if credentials exist, else a local Ollama model, else extractive."""
    p = g["provider"]
    if p != "auto":
        return p
    if claude_available():
        return "claude"
    if ollama["running"] and ollama["models"]:
        return "ollama"
    return "extractive"


@app.get("/api/generate")
def api_generate():
    qid = request.args.get("qid", "")
    override = request.args.get("provider")
    with LOCK:
        rec = STATE["queries"].get(qid)
        threshold = STATE["config"]["threshold"]
    if not rec:
        return Response(sse({"type": "error", "message": "Unknown query id"}), mimetype="text/event-stream")
    g = gen_settings()
    if override in ("claude", "ollama", "extractive"):
        g["provider"] = override
    ollama = G.ollama_status() if g["provider"] in ("auto", "ollama") else {"running": False, "models": []}
    provider = pick_provider(g, ollama)
    if provider == "ollama" and not g["ollama_model"] and ollama["models"]:
        g["ollama_model"] = ollama["models"][0]["name"]
    model = {"claude": g["claude_model"], "ollama": g["ollama_model"], "extractive": "sentence-extractor"}[provider]

    def gen():
        t0 = time.perf_counter()
        first, out, stats, note, used = None, [], {}, None, provider
        yield sse({"type": "meta", "engine": provider, "model": model, "requested": g["provider"],
                   "max_tokens": g["max_tokens"], "effort": g["effort"] if provider == "claude" else None})
        try:
            if g["no_context_guard"] and not rec.get("sources"):
                note = ("No-context guard: no source passed retrieval, so the model was not called. "
                        "Turn the guard off in Augment & Generate to see what the model does without context.")
                used = "guard"
                yield sse({"type": "meta", "engine": "guard", "model": "no model call", "note": note})
                stream = (("token", w) for w in re.findall(r"\S+\s*", G.GUARD_ANSWER))
            elif provider == "extractive":
                ans = G_extractive(rec, threshold)
                stream = (("token", w) for w in re.findall(r"\S+\s*", ans))
            elif provider == "ollama":
                if not model:
                    raise RuntimeError("No Ollama model installed. Download one in Generation settings.")
                stream = G.stream_ollama(model, rec["prompt"], g["max_tokens"])
            else:
                stream = G.stream_claude(model, rec["prompt"], g["max_tokens"], g["effort"],
                                         SECRETS["claude_api_key"] or None)
            for kind, val in stream:
                if kind == "token":
                    if first is None:
                        first = (time.perf_counter() - t0) * 1000
                    out.append(val)
                    yield sse({"type": "token", "text": val})
                    if used in ("extractive", "guard"):
                        time.sleep(0.02)
                else:
                    stats = val
        except Exception as e:
            msg = G.claude_error_message(e) if provider == "claude" else (
                "Ollama isn't running. Start the Ollama app, or pick another provider."
                if isinstance(e, (urllib_error.URLError, ConnectionError)) else f"{type(e).__name__}: {e}")
            if out:  # failed mid-stream: keep what we have
                yield sse({"type": "error", "message": msg})
                return
            # fall back to the offline generator so the pipeline still completes
            note = f"{provider} failed: {msg} Fell back to the offline extractive generator."
            yield sse({"type": "meta", "engine": "extractive", "model": "sentence-extractor", "note": note})
            ans = G_extractive(rec, threshold)
            for w in re.findall(r"\S+\s*", ans):
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                out.append(w)
                yield sse({"type": "token", "text": w})
                time.sleep(0.02)
            used = "extractive"
        total = (time.perf_counter() - t0) * 1000
        answer = "".join(out)
        tin = 0 if used == "guard" else (stats.get("input_tokens") or G.est_tokens(rec["prompt"]))
        tout = stats.get("output_tokens") or G.est_tokens(answer)
        gen_ms = max(1e-6, total - (first or 0))
        yield sse({"type": "done", "engine": used, "model": stats.get("model", model if used == provider else
                                                        "no model call" if used == "guard" else "sentence-extractor"),
                   "ttft_ms": first, "total_ms": total, "input_tokens": tin, "output_tokens": tout,
                   "tokens_estimated": not stats, "tok_per_s": (tout / (gen_ms / 1000)) if tout else 0,
                   "stop_reason": stats.get("stop_reason", "end"), "load_ms": stats.get("load_ms"),
                   "cost_usd": G.cost_usd(used, model, tin, tout), "note": note,
                   "analysis": G.analyze(answer, rec.get("sources", []))})

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def G_extractive(rec, threshold):
    srcs = rec.get("sources") or []
    # cite by the source labels the prompt used (after augmentation reordering)
    items = [{"rank": s["n"], "score": s["score"], "text": s["text"]} for s in srcs]
    return extractive_answer(rec["q"], items, threshold)


@app.get("/api/gen/settings")
def api_gen_settings_get():
    g = gen_settings()
    return jsonify({**g, "has_key": bool(SECRETS["claude_api_key"]),
                    "templates": {k: {"label": v["label"], "text": v["text"]} for k, v in G.TEMPLATES.items()},
                    "claude_models": G.CLAUDE_MODELS, "suggested_ollama": G.SUGGESTED_OLLAMA})


@app.post("/api/gen/settings")
def api_gen_settings_set():
    body = request.get_json(force=True)
    gen_settings()
    with LOCK:
        for k, v in body.items():
            if k in GEN_DEFAULTS:
                d = GEN_DEFAULTS[k]
                STATE["gen"][k] = bool(v) if isinstance(d, bool) else type(d)(v)
        if "api_key" in body:  # set or clear; held in server memory, never returned
            key = (body["api_key"] or "").strip()
            SECRETS["claude_api_key"] = key
            if body.get("remember") or (not key and os.path.isfile(ENV_PATH)):
                save_env_value("ANTHROPIC_API_KEY", key)  # remember on this laptop (or forget)
                if key:
                    os.environ["ANTHROPIC_API_KEY"] = key
                else:
                    os.environ.pop("ANTHROPIC_API_KEY", None)
    return api_gen_settings_get()


@app.post("/api/gen/test_key")
def api_test_key():
    """Check the Claude credentials with a free call (list models)."""
    try:
        import anthropic
        key = SECRETS["claude_api_key"] or None
        client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        models = [m.id for m in client.models.list(limit=20).data]
        return jsonify({"ok": True, "models": models})
    except Exception as e:
        return jsonify({"ok": False, "message": G.claude_error_message(e)})


@app.get("/api/gen/providers")
def api_gen_providers():
    g = gen_settings()
    ollama = G.ollama_status()
    return jsonify({
        "claude": {"available": claude_available(), "env_file": os.path.isfile(ENV_PATH),
                   "source": ("key entered in app" if SECRETS["claude_api_key"] else
                              "ANTHROPIC_API_KEY" if os.environ.get("ANTHROPIC_API_KEY") else
                              "ANTHROPIC_AUTH_TOKEN" if os.environ.get("ANTHROPIC_AUTH_TOKEN") else
                              "ant auth login profile" if claude_available() else None)},
        "ollama": {**ollama, "installed": bool(shutil.which("ollama"))},
        "extractive": {"available": True},
        "auto_resolves_to": pick_provider({**g, "provider": "auto"}, ollama),
    })


@app.post("/api/gen/ollama/pull")
def api_ollama_pull():
    model = (request.get_json(force=True).get("model") or "").strip()
    if not re.fullmatch(r"[\w.\-/:]+", model):
        return jsonify({"error": "bad model name"}), 400

    def gen():
        try:
            for ev in G.ollama_pull(model):
                yield sse({"type": "progress", **ev})
            with LOCK:
                gen_settings()
                STATE["gen"]["ollama_model"] = model
            yield sse({"type": "done", "model": model})
        except Exception as e:
            yield sse({"type": "error", "message": f"{type(e).__name__}: {e}"})
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/search")
def api_search():
    """Search the uploaded documents two ways:
    - semantic: rank indexed chunks by cosine similarity (same retriever as RAG)
    - keyword: exact (case-insensitive) matches in the raw document text, with snippets
    Keyword search works even before the index is built."""
    q = (request.args.get("q") or "").strip()
    limit = max(1, min(int(request.args.get("limit", 10)), 50))
    if not q:
        return jsonify({"q": q, "semantic": [], "keyword": [], "total_hits": 0})
    t0 = time.perf_counter()
    with LOCK:
        docs = list(STATE["docs"])
        idx = STATE["index"]
        nprobe = int(STATE["config"]["nprobe"])

    # keyword search over raw text: whole phrase first, else any query word
    words = [w for w in tokenize_preview(q) if w not in ENGLISH_STOP_WORDS] or tokenize_preview(q)
    phrase = re.compile(re.escape(q), re.I)
    anyword = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\w*", re.I) if words else None
    keyword, total = [], 0
    for d in docs:
        hits = list(phrase.finditer(d["text"]))
        mode = "phrase"
        if not hits and anyword:
            hits, mode = list(anyword.finditer(d["text"])), "words"
        if not hits:
            continue
        total += len(hits)
        snippets, last_end = [], -1
        for m in hits:
            if m.start() < last_end:  # skip hits already inside the previous snippet
                continue
            a, b = max(0, m.start() - 110), min(len(d["text"]), m.end() + 140)
            snippets.append({"text": re.sub(r"\s+", " ", d["text"][a:b]), "prefix": a > 0,
                             "suffix": b < len(d["text"]), "pos": m.start()})
            last_end = b
            if len(snippets) == 3:
                break
        keyword.append({"doc_id": d["id"], "doc": d["name"], "hits": len(hits), "mode": mode,
                        "snippets": snippets})
    keyword.sort(key=lambda x: (x["mode"] != "phrase", -x["hits"]))
    kw_ms = (time.perf_counter() - t0) * 1000

    semantic, sem_ms = [], None
    if idx:
        t1 = time.perf_counter()
        r = retrieve(idx, q, min(limit, len(idx["chunks"])), nprobe)
        sem_ms = (time.perf_counter() - t1) * 1000
        qw = set(tokenize_preview(q)) - set(ENGLISH_STOP_WORDS)
        for rank, i in enumerate(r["top"]):
            score = float(r["sims"][i])
            if score <= 0:
                continue
            c = idx["chunks"][int(i)]
            semantic.append({"rank": rank + 1, "chunk_id": int(i), "doc": c["doc"], "doc_id": c["doc_id"],
                             "color": c["color"], "score": round(score, 4), "text": c["text"],
                             "matched": sorted(set(tokenize_preview(c["text"])) & qw)})
    return jsonify({"q": q, "words": words, "semantic": semantic, "keyword": keyword,
                    "total_hits": total, "indexed": bool(idx), "keyword_ms": kw_ms, "semantic_ms": sem_ms})


@app.post("/api/query_log")
def api_query_log():
    body = request.get_json(force=True)
    with LOCK:
        STATE["query_log"].append(body)
        STATE["query_log"] = STATE["query_log"][-100:]
    return jsonify({"ok": True})


# ----------------------------------------------------------------------------
# Evaluation: Recall@K and MRR (retrieval quality)
# ----------------------------------------------------------------------------
@app.post("/api/eval")
def api_eval():
    body = request.get_json(silent=True) or {}
    with LOCK:
        idx = STATE["index"]
        if "items" in body:
            STATE["eval_set"] = [i for i in body["items"] if i.get("q") and i.get("doc")]
        items = list(STATE["eval_set"])
        nprobe = int(STATE["config"]["nprobe"])
    if not idx:
        return jsonify({"error": "Index not built yet."}), 400
    if not items:
        return jsonify({"error": "No evaluation questions. Add some first."}), 400
    ks = [1, 3, 5]
    rows, rr = [], []
    hits = {k: 0 for k in ks}
    t0 = time.perf_counter()
    for it in items:
        r = retrieve(idx, it["q"], len(idx["chunks"]), nprobe)
        rank = None
        for pos, i in enumerate(r["order"]):
            if idx["chunks"][int(i)]["doc"] == it["doc"] and r["sims"][i] > 0:
                rank = pos + 1
                break
        rr.append(1.0 / rank if rank else 0.0)
        for k in ks:
            if rank and rank <= k:
                hits[k] += 1
        top = int(r["order"][0])
        rows.append({"q": it["q"], "expected": it["doc"], "rank": rank,
                     "top_doc": idx["chunks"][top]["doc"], "top_score": round(float(r["sims"][top]), 4)})
    n = len(items)
    return jsonify({
        "n": n, "rows": rows, "mrr": sum(rr) / n,
        "recall": {f"@{k}": hits[k] / n for k in ks},
        "ms": (time.perf_counter() - t0) * 1000,
    })


# ----------------------------------------------------------------------------
# Knowledge base management
# ----------------------------------------------------------------------------
def doc_public(d):
    return {k: d[k] for k in ("id", "name", "kind", "loader", "pages", "chars", "words", "bytes",
                              "parse_ms", "est_tokens")} | {"preview": d["text"][:280]}


@app.post("/api/upload")
def api_upload():
    files = request.files.getlist("files")
    added, errors = [], []
    for f in files:
        raw = f.read()
        try:
            p = parse_file(f.filename, raw)
            if not p["text"].strip():
                errors.append(f"{f.filename}: no extractable text (scanned PDF?)")
                continue
            d = make_doc(f.filename, p["text"], p["kind"], p["pages"], p["loader"], p["parse_ms"], p["bytes"])
            with LOCK:
                STATE["docs"].append(d)
            added.append(doc_public(d))
        except Exception as e:
            errors.append(f"{f.filename}: {e}")
    return jsonify({"added": added, "errors": errors})


@app.post("/api/text")
def api_text():
    body = request.get_json(force=True)
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Empty text"}), 400
    name = (body.get("name") or f"pasted-{len(STATE['docs'])+1}.txt").strip()
    d = make_doc(name, text, "txt", 1, "paste")
    with LOCK:
        STATE["docs"].append(d)
    return jsonify({"added": [doc_public(d)]})


@app.delete("/api/docs/<doc_id>")
def api_delete_doc(doc_id):
    with LOCK:
        STATE["docs"] = [d for d in STATE["docs"] if d["id"] != doc_id]
    return jsonify({"ok": True})


@app.get("/api/docs/<doc_id>")
def api_get_doc(doc_id):
    with LOCK:
        for d in STATE["docs"]:
            if d["id"] == doc_id:
                return jsonify(doc_public(d) | {"text": d["text"]})
    return jsonify({"error": "not found"}), 404


@app.post("/api/reset")
def api_reset():
    with LOCK:
        STATE["docs"], STATE["index"], STATE["eval_set"] = [], None, []
        STATE["queries"], STATE["preset"] = {}, None
        STATE["config"] = dict(DEFAULT_CONFIG)
    return jsonify({"ok": True})


@app.post("/api/preset/<name>")
def api_preset(name):
    p = PRESETS.get(name)
    if not p:
        return jsonify({"error": "unknown preset"}), 404
    with LOCK:
        STATE["docs"] = [make_doc(f"{p['slug']}_{i+1}.txt", t, "txt", 1, "preset")
                         for i, t in enumerate(p["documents"])]
        STATE["config"].update(p["config"])
        STATE["config"]["persona"] = p["persona"]
        STATE["eval_set"] = [{"q": q, "doc": f"{p['slug']}_{d+1}.txt"} for q, d in p["eval"]]
        STATE["index"] = None
        STATE["preset"] = name
    return jsonify({"ok": True})


@app.get("/api/presets")
def api_presets():
    return jsonify({k: {"title": v["title"], "blurb": v["blurb"], "questions": v["questions"],
                        "tags": v["tags"]} for k, v in PRESETS.items()})


@app.post("/api/config")
def api_config():
    body = request.get_json(force=True)
    with LOCK:
        for k, v in body.items():
            if k in DEFAULT_CONFIG:
                STATE["config"][k] = type(DEFAULT_CONFIG[k])(v) if not isinstance(DEFAULT_CONFIG[k], bool) else bool(v)
        cfg = dict(STATE["config"])
    return jsonify(cfg)


@app.get("/api/state")
def api_state():
    with LOCK:
        idx = STATE["index"]
        out = {
            "docs": [doc_public(d) for d in STATE["docs"]],
            "config": STATE["config"], "preset": STATE["preset"], "eval_set": STATE["eval_set"],
            "model": MODEL, "llm_configured": claude_available(),
            "indexed": bool(idx), "query_log": STATE["query_log"][-30:],
        }
        if idx:
            out["index"] = {
                "chunks": idx["chunks"], "timings": idx["timings"], "chunk_stats": idx["chunk_stats"],
                "embed_stats": idx["embed_stats"], "store_stats": idx["store_stats"],
                "index_stats": idx["index_stats"], "points": idx["points"], "store": idx["store"],
                "vectors_meta": idx["vectors_meta"], "config": idx["config"], "built_at": idx["built_at"],
                "similarity": idx["similarity"],
                "stale": any(idx["config"].get(k) != STATE["config"].get(k) for k in INDEX_KEYS) or
                         len(STATE["docs"]) != len({c["doc_id"] for c in idx["chunks"]}),
            }
    return jsonify(out)


@app.get("/api/postings")
def api_postings():
    term = (request.args.get("term") or "").strip().lower()
    with LOCK:
        idx = STATE["index"]
    if not idx:
        return jsonify({"error": "no index"}), 400
    vocab = idx["vectorizer"].vocabulary_
    if term not in vocab:
        near = [t for t in idx["vocab"].tolist() if t.startswith(term[:3])][:12] if term else []
        return jsonify({"term": term, "found": False, "suggest": near})
    j = vocab[term]
    csc = idx["csc"]
    s, e = csc.indptr[j], csc.indptr[j + 1]
    rows, vals = csc.indices[s:e], csc.data[s:e]
    order = np.argsort(-vals)
    posts = [{"chunk_id": int(rows[o]), "weight": round(float(vals[o]), 4),
              "doc": idx["chunks"][int(rows[o])]["doc"], "color": idx["chunks"][int(rows[o])]["color"]} for o in order]
    return jsonify({"term": term, "found": True, "df": len(posts), "idf": round(float(idx["idf"][j]), 4),
                    "postings": posts})


@app.get("/api/index/stream")
def api_index_stream():
    return Response(run_indexing(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
def root():
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    print(f"\n  RAG Studio running ->  http://127.0.0.1:{port}\n  Generator model: {MODEL}\n")
    url = f"http://127.0.0.1:{port}"
    if os.environ.get("RAG_NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: __import__("webbrowser").open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
