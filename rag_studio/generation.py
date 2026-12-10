"""
Augmentation and generation stages for RAG Studio.

Augmentation (the "A" in RAG): turn the retrieved chunks into the prompt.
  filter -> de-duplicate / trim overlap -> fit a token budget -> order ->
  label sources -> render a prompt template.
  Every decision is logged so the UI can show why a chunk was kept or dropped.

Generation (the "G"): stream an answer from one of three providers
  - claude    : Anthropic Messages API (key from env, `ant auth login`, or entered in the UI)
  - ollama    : a local model served by Ollama (http://127.0.0.1:11434)
  - extractive: offline fallback that quotes the best-matching sentences
and then check the answer against the sources (citations, abstention,
sentence-level lexical support).
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP = set(ENGLISH_STOP_WORDS)
OLLAMA_URL = "http://127.0.0.1:11434"

# USD per million tokens (input, output) - Claude API list prices
CLAUDE_MODELS = {
    "claude-opus-5-5": {"label": "Claude Opus 5.5", "price": (4.00, 20.00), "fallbacks": True},
    "claude-sonnet-5-5": {"label": "Claude Sonnet 5.5", "price": (2.00, 10.00), "fallbacks": True},
    "claude-haiku-5-5": {"label": "Claude Haiku 5.5", "price": (0.10, 0.50), "fallbacks": False},
}

SUGGESTED_OLLAMA = [
    {"name": "qwen2.5:0.5b", "size": "~400 MB", "note": "tiny, fastest"},
    {"name": "llama3.2:1b", "size": "~1.3 GB", "note": "small, decent"},
    {"name": "llama3.2:3b", "size": "~2.0 GB", "note": "better answers"},
    {"name": "qwen2.5:3b", "size": "~1.9 GB", "note": "good at following rules"},
]

TEMPLATES = {
    "grounded": {
        "label": "Course grounded prompt (RAGEngine.ask)",
        "text": (
            "You are {persona}. Answer using ONLY the context below.\n"
            "If the answer isn't in the context, say you don't have that information.\n"
            "Cite sources like [Source 1] where relevant.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        ),
    },
    "strict": {
        "label": "Strict: cite every sentence",
        "text": (
            "You are {persona}.\n"
            "Rules:\n"
            "1. Use ONLY the numbered sources below. Do not use outside knowledge.\n"
            "2. End every sentence with the source(s) it comes from, like [Source 2].\n"
            "3. If the sources do not contain the answer, reply exactly: "
            "\"I don't have that information.\"\n\n"
            "Sources:\n{context}\n\nQuestion: {question}\nAnswer:"
        ),
    },
    "concise": {
        "label": "Concise: two sentences max",
        "text": (
            "You are {persona}. Using only the context, answer in at most two short sentences "
            "and cite sources like [Source 1]. If the context does not answer it, say you don't "
            "have that information.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        ),
    },
    "reasoning": {
        "label": "Evidence first, then answer",
        "text": (
            "You are {persona}. Work only from the context.\n"
            "First write 'Evidence:' and list the facts from the context that bear on the question, "
            "each with its [Source n]. Then write 'Answer:' with the answer, citing sources. "
            "If no evidence is found, say you don't have that information.\n\n"
            "Context:\n{context}\n\nQuestion: {question}"
        ),
    },
    "custom": {"label": "Custom template (edit below)", "text": ""},
}

GUARD_ANSWER = "I don't have that information in the indexed documents."

ABSTAIN_RE = re.compile(
    r"(don'?t|do not|doesn'?t|does not) have (that|this|enough|the|any)?\s*information|"
    r"not (contained |mentioned |provided )?in the (context|sources|documents)|"
    r"(cannot|can't|could not|couldn't) find|no information (about|on)", re.I)


def est_tokens(text: str) -> int:
    return max(0, round(len(text) / 4))


def words(text):
    return re.findall(r"(?u)\b\w\w+\b", text.lower())


def stems(text):
    return {w[:5] for w in words(text) if w not in STOP and len(w) > 2}


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------
def augment(query: str, retrieved: list, cfg: dict) -> dict:
    t0 = time.perf_counter()
    steps, dropped = [], []
    items = [dict(r) for r in retrieved]
    steps.append(f"Start with the top-{len(items)} retrieved chunks.")

    # 1. relevance filter
    if cfg.get("filter_threshold", True):
        th = float(cfg.get("threshold", 0.1))
        keep = []
        for r in items:
            if r["score"] < th:
                dropped.append({**_brief(r), "reason": f"score {r['score']:.3f} < threshold {th:.2f}"})
            else:
                keep.append(r)
        if len(keep) != len(items):
            steps.append(f"Relevance filter dropped {len(items) - len(keep)} chunk(s) below {th:.2f}.")
        items = keep

    # 2. de-duplicate and trim overlap between chunks of the same document
    if cfg.get("dedupe", True):
        keep = []
        for r in items:
            dup = next((k for k in keep if _jaccard(k["text"], r["text"]) > 0.8), None)
            if dup:
                dropped.append({**_brief(r), "reason": f"near-duplicate of chunk #{dup['chunk_id']}"})
                continue
            for k in keep:  # remove words this chunk shares with an earlier kept neighbour
                if k.get("doc_id") == r.get("doc_id") and k["start"] <= r["start"] < k["end"]:
                    n = min(k["end"] - r["start"], len(r["text"].split()) - 1)
                    if n > 0:
                        r["text"] = " ".join(r["text"].split()[n:])
                        r["trimmed"] = r.get("trimmed", 0) + n
                        steps.append(f"Trimmed {n} overlapping words from chunk #{r['chunk_id']} "
                                     f"(already in chunk #{k['chunk_id']}).")
            keep.append(r)
        items = keep

    # 3. token budget for the context
    budget = int(cfg.get("max_context_tokens", 0) or 0)
    if budget > 0:
        keep, used = [], 0
        for r in items:
            t = est_tokens(r["text"])
            if used + t <= budget:
                keep.append(r)
                used += t
            elif budget - used > 40:  # fit a truncated piece
                n_words = int((budget - used) * 4 / 6)
                r["text"] = " ".join(r["text"].split()[:n_words]) + " …"
                r["truncated"] = True
                keep.append(r)
                steps.append(f"Truncated chunk #{r['chunk_id']} to fit the {budget}-token budget.")
                used = budget
            else:
                dropped.append({**_brief(r), "reason": f"over the {budget}-token context budget"})
        items = keep

    # 4. ordering
    order = cfg.get("context_order", "relevance")
    if order == "reverse":
        items = items[::-1]
        steps.append("Ordered least → most relevant, so the best chunk sits next to the question.")
    elif order == "sandwich" and len(items) > 2:
        front, back = items[0::2], items[1::2]
        items = front + back[::-1]
        steps.append("Sandwich order: strongest chunks at the start and end, weakest in the middle "
                     "(mitigates 'lost in the middle').")
    elif order == "document":
        items = sorted(items, key=lambda r: (r["doc"], r["start"]))
        steps.append("Ordered by document and position (reads like the source).")
    else:
        steps.append("Ordered by relevance (best first).")

    # 5. label sources and render the template
    show_names = cfg.get("show_doc_names", False)
    sources = []
    for n, r in enumerate(items, 1):
        label = f"[Source {n}]" + (f" ({r['doc']})" if show_names else "")
        sources.append({**_brief(r), "n": n, "label": label, "text": r["text"],
                        "trimmed": r.get("trimmed", 0), "truncated": r.get("truncated", False),
                        "tokens": est_tokens(r["text"])})
    context = "\n\n".join(f"{s['label']}: {s['text']}" for s in sources) or "(no relevant context found)"

    tkey = cfg.get("template", "grounded")
    tmpl = cfg.get("custom_template", "") if tkey == "custom" else TEMPLATES.get(tkey, TEMPLATES["grounded"])["text"]
    if not tmpl.strip():
        tmpl = TEMPLATES["grounded"]["text"]
    if "{context}" not in tmpl:
        tmpl += "\n\nContext:\n{context}"
    if "{question}" not in tmpl:
        tmpl += "\n\nQuestion: {question}"
    persona = cfg.get("persona") or "a helpful assistant"
    prompt = tmpl.replace("{persona}", persona).replace("{context}", context).replace("{question}", query)

    total, ctx_t, q_t = est_tokens(prompt), est_tokens(context), est_tokens(query)
    if not sources:
        steps.append("No chunk survived: the model gets an empty context and should abstain.")
    return {
        "prompt": prompt, "sources": sources, "dropped": dropped, "steps": steps,
        "template": tkey, "order": order, "budget": budget,
        "tokens": {"instructions": max(0, total - ctx_t - q_t), "context": ctx_t, "question": q_t, "total": total},
        "ms": (time.perf_counter() - t0) * 1000,
    }


def _brief(r):
    return {k: r.get(k) for k in ("chunk_id", "doc", "doc_id", "color", "score", "rank")}


def _jaccard(a, b):
    A, B = set(words(a)), set(words(b))
    return len(A & B) / max(1, len(A | B))


# ----------------------------------------------------------------------------
# Answer analysis (grounding report)
# ----------------------------------------------------------------------------
def analyze(answer: str, sources: list) -> dict:
    n_src = len(sources)
    cites = [int(x) for x in re.findall(r"\[Source\s*(\d+)\]", answer)]
    valid = sorted({c for c in cites if 1 <= c <= n_src})
    invalid = sorted({c for c in cites if not 1 <= c <= n_src})
    abstained = bool(ABSTAIN_RE.search(answer))

    src_stems = [stems(s["text"]) for s in sources]
    all_stems = set().union(*src_stems) if src_stems else set()
    body = re.sub(r"\[Source\s*\d+\]", "", answer)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(words(s)) >= 4]
    rows, supported = [], 0
    for s in sentences:
        st = stems(s)
        if not st or ABSTAIN_RE.search(s):  # an abstention needs no source support
            continue
        cover = len(st & all_stems) / len(st)
        best = max(range(n_src), key=lambda i: len(st & src_stems[i])) + 1 if n_src else None
        ok = cover >= 0.6
        supported += ok
        rows.append({"text": s[:240], "support": round(cover, 2), "ok": ok, "best_source": best})
    return {
        "citations": len(cites), "cited_sources": valid, "invalid_citations": invalid,
        "uncited_sources": [s["n"] for s in sources if s["n"] not in valid],
        "abstained": abstained, "sentences": rows,
        "support_rate": (supported / len(rows)) if rows else (1.0 if abstained else 0.0),
        "method": "lexical overlap of answer sentences with the provided sources (a proxy, not an LLM judge)",
    }


# ----------------------------------------------------------------------------
# Providers
# ----------------------------------------------------------------------------
def ollama_status(timeout=1.5) -> dict:
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=timeout) as r:
            tags = json.load(r)
        models = [{"name": m["name"], "size": m.get("size", 0),
                   "params": (m.get("details") or {}).get("parameter_size", "")} for m in tags.get("models", [])]
        return {"running": True, "models": models}
    except Exception as e:
        return {"running": False, "models": [], "error": type(e).__name__}


def ollama_pull(model: str):
    """Yield progress dicts while Ollama downloads a model."""
    req = urllib.request.Request(OLLAMA_URL + "/api/pull", method="POST",
                                 data=json.dumps({"model": model, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if line.strip():
                yield json.loads(line)


def stream_ollama(model, prompt, max_tokens):
    """Yield ('token', text) then ('done', stats)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "options": {"num_predict": int(max_tokens)}}
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", method="POST", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            txt = (ev.get("message") or {}).get("content", "")
            if txt:
                yield "token", txt
            if ev.get("done"):
                yield "done", {
                    "input_tokens": ev.get("prompt_eval_count", 0), "output_tokens": ev.get("eval_count", 0),
                    "load_ms": ev.get("load_duration", 0) / 1e6, "eval_ms": ev.get("eval_duration", 0) / 1e6,
                    "stop_reason": ev.get("done_reason", "stop"),
                }


def stream_claude(model, prompt, max_tokens, effort, api_key=None):
    """Yield ('token', text) then ('done', stats). Raises anthropic errors."""
    import anthropic
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    kwargs = dict(model=model, max_tokens=int(max_tokens), output_config={"effort": effort},
                  messages=[{"role": "user", "content": prompt}])
    if CLAUDE_MODELS.get(model, {}).get("fallbacks"):
        ctx = client.beta.messages.stream(**kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    else:
        ctx = client.messages.stream(**kwargs)
    with ctx as stream:
        for text in stream.text_stream:
            yield "token", text
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "token", "\n\n[The model declined this request.]"
    yield "done", {"input_tokens": final.usage.input_tokens, "output_tokens": final.usage.output_tokens,
                   "stop_reason": final.stop_reason, "model": final.model}


def claude_error_message(e) -> str:
    import anthropic
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude rejected the API key (401). Check the key in Generation settings."
    if isinstance(e, anthropic.PermissionDeniedError):
        return "This API key can't use that model (403)."
    if isinstance(e, anthropic.NotFoundError):
        return "Model not found (404). Pick another Claude model."
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited by the API (429). Wait a moment and retry."
    if isinstance(e, anthropic.APIStatusError):
        return f"Claude API error {e.status_code}: {getattr(e, 'message', e)}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach the Claude API (network)."
    if "api_key" in str(e).lower() or "auth" in str(e).lower():
        return "No Claude credentials. Enter an API key in Generation settings, or set ANTHROPIC_API_KEY."
    return f"{type(e).__name__}: {e}"


def cost_usd(provider, model, tin, tout):
    if provider != "claude" or model not in CLAUDE_MODELS:
        return 0.0
    pin, pout = CLAUDE_MODELS[model]["price"]
    return (tin * pin + tout * pout) / 1e6
