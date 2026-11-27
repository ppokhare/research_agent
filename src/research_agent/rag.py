"""Plain RAG baseline: dense retrieval + Nemotron answer, citations required.

This is deliberately the simple baseline: embed the question, cosine-search
the FAISS index, stuff top-k chunks into the prompt, answer with citations.
No reranker, no tools, no planning — that is what the agent adds later.

Model: Nemotron-3-Ultra via OpenRouter (free tier), configurable with
RAG_MODEL. API key from OPENROUTER_API_KEY.
LangSmith tracing: set LANGSMITH_TRACING=true + LANGSMITH_API_KEY and the
@traceable calls below log tokens, latency and tool calls automatically.
"""

import json
import os
import re
import time
from pathlib import Path

import faiss
import numpy as np
from langsmith import traceable
from openai import OpenAI
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = REPO_ROOT / "dataset" / "index"

RAG_MODEL = os.environ.get("RAG_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
TOP_K = int(os.environ.get("RAG_TOP_K", "8"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")

ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})\b")

# Query format depends on the embedding model: NV-Embed-v2 needs its
# instruction prefix; bge-m3 takes the plain question.
if "NV-Embed" in EMBED_MODEL:
    QUERY_INSTRUCT = "Instruct: Given a question, retrieve passages that answer the question\nQuery: "
else:
    QUERY_INSTRUCT = ""

_PROMPT = """Answer the question using ONLY the passages below. Every factual claim must cite the paper it comes from, in the form [arXiv:ID]. If the passages do not contain the answer, say so — do not invent anything.

Question: {question}

Passages:
{context}

Answer with citations:"""


def _client() -> OpenAI:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)


class RagIndex:
    """Loads the FAISS index + chunks once; call .search(question, k)."""

    def __init__(self):
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        # Read line-by-line (split on \n only). Do NOT use .splitlines():
        # chunk text can contain U+2028/U+2029, which json.dumps leaves raw
        # and splitlines() treats as line breaks, tearing a record in two.
        self.chunks = []
        with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))
        assert len(self.chunks) == self.index.ntotal, (
            f"chunks.jsonl rows ({len(self.chunks)}) != FAISS rows ({self.index.ntotal})"
        )
        self.embedder = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)

    def search(self, question: str, k: int = TOP_K):
        query = self.embedder.encode(
            [f"{QUERY_INSTRUCT}{question}"],
            normalize_embeddings=True,
        )
        scores, idxs = self.index.search(np.asarray(query, dtype="float32"), k)
        return [
            {**self.chunks[i], "score": float(s)} for i, s in zip(idxs[0], scores[0])
        ]


def _format_context(chunks) -> str:
    return "\n\n".join(
        f"[arXiv:{c['paper_id']} p.{c['page']}] {c['text']}" for c in chunks
    )


def parse_cited_ids(text: str) -> list[str]:
    return sorted(set(ARXIV_ID_RE.findall(text or "")))


@traceable(name="rag_answer", run_type="chain")
def answer(question: str, index: RagIndex, k: int = TOP_K) -> dict:
    """Run one RAG question. Returns answer, citations, usage, latency."""
    t0 = time.time()
    chunks = index.search(question, k)
    context = _format_context(chunks)
    resp = _client().chat.completions.create(
        model=RAG_MODEL,
        messages=[
            {
                "role": "user",
                "content": _PROMPT.format(question=question, context=context),
            }
        ],
        temperature=0.0,
    )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    return {
        "answer": text,
        "cited_papers": parse_cited_ids(text),
        "retrieved_papers": sorted({c["paper_id"] for c in chunks}),
        "retrieved_scores": [round(c["score"], 3) for c in chunks],
        "model": RAG_MODEL,
        "latency_s": round(time.time() - t0, 2),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
