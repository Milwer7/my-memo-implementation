"""Corpus data model: documents, chunks, and document groups (paper Sec. 4.1, App. D)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel


class Document(BaseModel):
    id: str
    title: str = ""
    text: str
    meta: dict[str, Any] = {}


class EvalItem(BaseModel):
    id: str
    question: str
    answers: list[str]  # gold answer + aliases
    supporting_doc_ids: list[str] = []  # S(q); used only by the Perfect Retrieval baseline


@dataclass
class Chunk:
    id: str
    doc_id: str
    index: int
    title: str
    text: str


@dataclass
class ChunkingConfig:
    # Paper (App. D): NarrativeQA uses a 6,400-word sliding window with a 640-word overlap;
    # short documents (MuSiQue, BrowseComp-Plus) are a single chunk.
    window_words: int = 6400
    overlap_words: int = 640


_WS = re.compile(r"\S+")


def chunk_document(doc: Document, cfg: ChunkingConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkingConfig()
    if cfg.overlap_words >= cfg.window_words:
        raise ValueError("overlap_words must be smaller than window_words")
    # Keep original whitespace inside a window by slicing on word spans.
    spans = [m.span() for m in _WS.finditer(doc.text)]
    if len(spans) <= cfg.window_words:
        return [Chunk(f"{doc.id}#0", doc.id, 0, doc.title, doc.text.strip())]
    chunks: list[Chunk] = []
    step = cfg.window_words - cfg.overlap_words
    start = 0
    while start < len(spans):
        end = min(start + cfg.window_words, len(spans))
        text = doc.text[spans[start][0] : spans[end - 1][1]]
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, len(chunks), doc.title, text))
        if end == len(spans):
            break
        start += step
    return chunks


@dataclass
class CorpusIndex:
    """Documents + their chunks + groups of chunk ids used by cross-document synthesis."""

    documents: list[Document]
    chunk_cfg: ChunkingConfig = field(default_factory=ChunkingConfig)
    chunks: list[Chunk] = field(init=False)
    by_doc: dict[str, list[Chunk]] = field(init=False)

    def __post_init__(self) -> None:
        self.by_doc = {d.id: chunk_document(d, self.chunk_cfg) for d in self.documents}
        self.chunks = [c for cs in self.by_doc.values() for c in cs]

    def chunk_groups(self, doc_groups: list[list[str]] | None) -> list[list[str]]:
        """Expand document groups into chunk-id groups.

        A multi-chunk document always forms its own group (its chunks are topically related,
        paper Sec. 4.1 Step 5). User/dataset-provided document groups are expanded to all the
        chunks of their member documents.
        """
        groups: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()

        def add(ids: list[str]) -> None:
            key = tuple(sorted(ids))
            if len(ids) >= 2 and key not in seen:
                seen.add(key)
                groups.append(ids)

        for chunks in self.by_doc.values():
            add([c.id for c in chunks])
        for g in doc_groups or []:
            add([c.id for d in g if d in self.by_doc for c in self.by_doc[d]])
        return groups


def auto_group(documents: list[Document], group_size: int = 6) -> list[list[str]]:
    """Fallback grouping for corpora without labels: each doc + its BM25 nearest neighbours.

    Groups are deduplicated, so the count is at most len(documents).
    """
    from rank_bm25 import BM25Okapi

    if len(documents) < 2:
        return []
    toks = [tokenize(f"{d.title} {d.text}") for d in documents]
    bm25 = BM25Okapi(toks)
    groups: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for i, d in enumerate(documents):
        scores = bm25.get_scores(toks[i][:256])
        order = [j for j in scores.argsort()[::-1] if j != i][: group_size - 1]
        ids = [d.id] + [documents[j].id for j in order]
        key = tuple(sorted(ids))
        if key not in seen:
            seen.add(key)
            groups.append(ids)
    return groups


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the of to in on for and or is are was were be by with as at from that this it its "
    "which who whom what when where why how did does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]
