"""Custom tools for the deep research agent (closed 100-paper arXiv corpus).

Two tools, both backed by the same FAISS index the RAG baseline uses:

- search_corpus: semantic search over all 9,419 chunks.
- read_paper: fetch passages from ONE paper by arXiv ID, for verification
  before a claim is cited. Ranks that paper's passages against an optional
  query via the corpus-wide search; falls back to the paper's opening
  chunks (abstract / introduction) when no query is given.

No web access: closed-corpus by design.
"""

import os
from pathlib import Path

import rag
from langchain_core.tools import tool

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = REPO_ROOT / "dataset" / "index"

READ_MAX_CHARS = int(os.environ.get("AGENT_READ_MAX_CHARS", "6000"))

_INDEX = None
_CHUNKS_BY_PAPER = None


def _get_index() -> rag.RagIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = rag.RagIndex()
    return _INDEX


def _chunks_by_paper() -> dict:
    global _CHUNKS_BY_PAPER
    if _CHUNKS_BY_PAPER is None:
        by: dict[str, list] = {}
        for c in _get_index().chunks:
            by.setdefault(c["paper_id"], []).append(c)
        _CHUNKS_BY_PAPER = by
    return _CHUNKS_BY_PAPER


def _format(chunks) -> str:
    out, total = [], 0
    for c in chunks:
        block = f"[arXiv:{c['paper_id']} p.{c['page']}] {c['text']}"
        if total + len(block) > READ_MAX_CHARS and out:
            break
        out.append(block)
        total += len(block)
    return "\n\n".join(out)


@tool
def search_corpus(query: str, k: int = 8) -> str:
    """Search the closed 100-paper arXiv corpus for passages relevant to a query.

    Returns the top-k matching chunks, each labelled with its arXiv ID and
    page number. Use differently-worded queries when the first search misses
    a paper or an angle — retrieval is the main failure mode, so search more
    than once before concluding the corpus lacks something.
    """
    index = _get_index()
    chunks = index.search(query, k=k)
    if not chunks:
        return "No passages found."
    return _format(chunks)


@tool
def read_paper(paper_id: str, query: str = "") -> str:
    """Read passages from ONE paper in the corpus, by arXiv ID (e.g. '2409.12122').

    Use this to verify a claim before citing the paper: with a query, it
    returns that paper's passages most relevant to the query; without one,
    it returns the paper's opening chunks (abstract / introduction). Only
    cite a paper after read_paper has shown you the passage that supports
    the claim.
    """
    paper_id = paper_id.strip()
    by = _chunks_by_paper()
    if paper_id not in by:
        return (
            f"No paper {paper_id} in the corpus. "
            "Only cite papers returned by search_corpus."
        )
    mine = []
    if query:
        hits = _get_index().search(query, k=50)
        mine = [c for c in hits if c["paper_id"] == paper_id][:5]
    if not mine:
        mine = by[paper_id][:4]
    return _format(mine)
