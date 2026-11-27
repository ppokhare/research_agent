"""Ingest the 100 pinned PDFs into a FAISS index for the RAG baseline.

Reads dataset/corpus/*.pdf, chunks each paper (section-aware paragraphs,
~1200 chars with overlap), embeds chunks and writes:
    dataset/index/faiss.index   - FAISS IndexFlatIP over L2-normalized vectors
    dataset/index/chunks.jsonl  - one record per chunk (paper_id, page, text)
    dataset/index/meta.json     - embedding model, dim, chunk count, date

Run once (indexing is the slow part):
    uv run --env-file .env python src/research_agent/ingest.py

embedding model choise:
    BAAI/bge-m3: 1024-dim, ~1 GB
    nvidia/NV-Embed-v2: ~15 GB

pypdf can return lone surrogates / NUL bytes from
math-symbol fonts, which the tokenizer cannot encode — chunk text is
sanitized first, empty chunks are dropped, and any block that still fails
is retried chunk-by-chunk with the bad chunk logged and zero-filled.
Embeddings are saved incrementally (dataset/index/embeddings.npy), so a
re-run after a crash resumes instead of starting from zero.
"""

import json
import os
import re
import sys
from datetime import date
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "dataset" / "corpus"
INDEX_DIR = REPO_ROOT / "dataset" / "index"

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
CHUNK_CHARS = 1200
OVERLAP_CHARS = 200
EMBED_BLOCK = 512  # chunks per incremental save
EMBED_PATH = INDEX_DIR / "embeddings.npy"
PROGRESS_PATH = INDEX_DIR / "embed-progress.json"


def sanitize(text) -> str:
    """Make pypdf output safe for the tokenizer: drop NULs and lone
    surrogates (common in math-symbol fonts), which encode_batch rejects."""
    if not isinstance(text, str):
        return ""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8", "ignore")


def _split_long_paragraph(p: str, max_chars: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries (hard-split if a
    single sentence is still too long)."""
    sents = re.split(r"(?<=[.!?])\s+", p)
    pieces, buf = [], ""
    for s in sents:
        if buf and len(buf) + len(s) + 1 > max_chars:
            pieces.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}" if buf else s
    if buf:
        pieces.append(buf)
    out = []
    for piece in pieces:
        while len(piece) > max_chars:
            out.append(piece[:max_chars])
            piece = piece[max_chars - OVERLAP_CHARS :]
        out.append(piece)
    return out


def chunk_page(text: str, paper_id: str, page: int):
    """Split one page into ~CHUNK_CHARS chunks on paragraph boundaries."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # pypdf often returns a whole page as one "paragraph" (single \n only),
    # so pre-split any oversized paragraph — otherwise a page becomes a
    # single 3,000-char chunk and the 1200-char target is meaningless.
    units = []
    for p in paras:
        units.extend(
            _split_long_paragraph(p, CHUNK_CHARS) if len(p) > CHUNK_CHARS else [p]
        )
    chunks, buf = [], ""
    for u in units:
        if buf and len(buf) + len(u) + 1 > CHUNK_CHARS:
            chunks.append(buf)
            # overlap: carry the tail of the previous chunk
            buf = (
                buf[-OVERLAP_CHARS:] + "\n" + u
                if len(buf) > OVERLAP_CHARS
                else buf + "\n" + u
            )
        else:
            buf = f"{buf}\n{u}" if buf else u
    if buf:
        chunks.append(buf)
    return [
        {"paper_id": paper_id, "page": page, "chunk_idx": i, "text": c}
        for i, c in enumerate(chunks)
    ]


def _embed_block(model, block, kept, start, dim):
    """Embed one block; on failure, retry chunk-by-chunk, logging and
    zero-filling any chunk that still fails (a zero vector scores 0
    against every query, so it can never surface in retrieval)."""
    try:
        return np.asarray(
            model.encode(
                block, batch_size=16, normalize_embeddings=True, show_progress_bar=False
            ),
            dtype="float32",
        )
    except Exception as e:  # noqa: BLE001
        print(
            f"  block @{start} failed ({e}); retrying chunk-by-chunk", file=sys.stderr
        )
        rows = []
        for i, t in enumerate(block):
            try:
                rows.append(
                    model.encode(
                        [t],
                        batch_size=1,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )[0]
                )
            except Exception as e2:  # noqa: BLE001
                c = kept[start + i]
                print(
                    f"  SKIP chunk {start + i} ({c['paper_id']} p.{c['page']}): {e2}",
                    file=sys.stderr,
                )
                rows.append(np.zeros(dim, dtype="float32"))
        return np.asarray(rows, dtype="float32")


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(CORPUS_DIR.glob("*.pdf"))
    print(f"Found {len(pdfs)} PDFs in {CORPUS_DIR}")
    if len(pdfs) != 100:
        print(f"WARNING: expected 100 PDFs, found {len(pdfs)}", file=sys.stderr)

    all_chunks = []
    for pdf in pdfs:
        # filename 2501.12948v2.pdf -> paper_id 2501.12948
        paper_id = re.sub(r"v\d+\.pdf$", "", pdf.name)
        try:
            reader = PdfReader(str(pdf))
        except Exception as e:  # noqa: BLE001
            print(f"  SKIP {pdf.name}: {e}", file=sys.stderr)
            continue
        n = 0
        for pageno, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text() or ""
            except Exception as e:  # noqa: BLE001
                print(f"  WARN {paper_id} p.{pageno}: {e}", file=sys.stderr)
                continue
            cs = chunk_page(text, paper_id, pageno)
            all_chunks.extend(cs)
            n += len(cs)
        print(f"  {paper_id}: {len(reader.pages)} pages -> {n} chunks", flush=True)

    print(f"Total chunks: {len(all_chunks)}")

    # Sanitize + drop empties before encoding (kept order == embedding order).
    kept = []
    for c in all_chunks:
        t = sanitize(c["text"])
        if t.strip():
            kept.append({**c, "text": t})
    print(f"Chunks after sanitize: {len(kept)} (dropped {len(all_chunks) - len(kept)})")

    # Passages are encoded with no instruction prefix (true for both
    # bge-m3 and NV-Embed-v2 in this setup; the query-side prefix, if any,
    # lives in rag.py).
    print(f"Loading embedding model {EMBED_MODEL} ...", flush=True)
    model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
    dim = model.get_embedding_dimension()
    texts = [c["text"] for c in kept]

    # Resume from a previous partial run if the chunk list matches.
    done, parts = 0, []
    if EMBED_PATH.exists() and PROGRESS_PATH.exists():
        try:
            prog = json.loads(PROGRESS_PATH.read_text())
            if prog.get("embed_model") == EMBED_MODEL and prog.get("n_chunks") == len(
                kept
            ):
                parts.append(np.load(str(EMBED_PATH)))
                done = int(parts[0].shape[0])
                print(f"Resuming: {done}/{len(kept)} already embedded")
        except Exception as e:  # noqa: BLE001
            print(f"  ignoring stale partial embeddings: {e}", file=sys.stderr)
            parts, done = [], 0

    print("Embedding chunks (one-time cost) ...", flush=True)
    for start in range(done, len(texts), EMBED_BLOCK):
        block = texts[start : start + EMBED_BLOCK]
        parts.append(_embed_block(model, block, kept, start, dim))
        done = start + len(block)
        np.save(str(EMBED_PATH), np.concatenate(parts, axis=0))
        PROGRESS_PATH.write_text(
            json.dumps(
                {"embed_model": EMBED_MODEL, "n_chunks": len(kept), "done": done}
            )
        )
        print(f"  embedded {done}/{len(texts)}", flush=True)

    emb = np.concatenate(parts, axis=0)
    index = faiss.IndexFlatIP(dim)
    index.add(np.asarray(emb, dtype="float32"))
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))

    with open(INDEX_DIR / "chunks.jsonl", "w") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (INDEX_DIR / "meta.json").write_text(
        json.dumps(
            {
                "embed_model": EMBED_MODEL,
                "dim": dim,
                "n_chunks": len(kept),
                "n_papers": len(pdfs),
                "chunk_chars": CHUNK_CHARS,
                "overlap_chars": OVERLAP_CHARS,
                "date": str(date.today()),
            },
            indent=2,
        )
    )
    EMBED_PATH.unlink(missing_ok=True)
    PROGRESS_PATH.unlink(missing_ok=True)
    print(f"Done. Index: {dim}-dim, {len(kept)} chunks -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
