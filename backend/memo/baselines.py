"""Baselines from paper Sec. 5: No Context, BM25, dense retrieval, Perfect Retrieval.

Retrieval baselines use top-k (default 9) with adaptive backoff: k is reduced until the
retrieved context fits the Executive's context window. Passages are the same chunks used by
synthesis (whole document for short docs, 6,400-word windows for long ones); a passage that
alone exceeds the budget is truncated.
(HippoRAG2 and Cartridges are not re-implemented here.)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import prompts as P
from .config import RetrievalConfig
from .corpus import Chunk, ChunkingConfig, CorpusIndex, Document, EvalItem, tokenize
from .llm import ChatModel, chat_json

log = logging.getLogger(__name__)


class Retriever:
    name = "base"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def search(self, query: str, k: int) -> list[Chunk]:
        raise NotImplementedError


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        super().__init__(chunks)
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") or ["_"] for c in chunks])

    def search(self, query: str, k: int) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(query))
        return [self.chunks[i] for i in np.argsort(scores)[::-1][:k]]


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, chunks: list[Chunk], model_name: str, device: str, cache: Path | None = None):
        from sentence_transformers import SentenceTransformer  # optional dependency

        super().__init__(chunks)
        self.model = SentenceTransformer(model_name, device=device)
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        key = f"{model_name.replace('/', '_')}_{len(chunks)}"
        path = cache / f"emb_{key}.npy" if cache else None
        if path and path.exists():
            self.emb = np.load(path)
        else:
            self.emb = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.emb)

    def search(self, query: str, k: int) -> list[Chunk]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return [self.chunks[i] for i in np.argsort(self.emb @ q)[::-1][:k]]


def fit_context(passages: list[Chunk], cfg: RetrievalConfig) -> list[tuple[str, str]]:
    """Adaptive backoff: drop the lowest-ranked passages until the context fits."""
    budget_chars = int((cfg.executive_context_tokens - cfg.reserve_tokens) * cfg.chars_per_token)
    k = len(passages)
    while k > 0:
        total = sum(len(p.text) + len(p.title) + 8 for p in passages[:k])
        if total <= budget_chars:
            return [(p.title, p.text) for p in passages[:k]]
        k -= 1
    if not passages:
        return []
    p = passages[0]
    return [(p.title, p.text[: max(0, budget_chars - len(p.title) - 8)])]


class BaselineRunner:
    def __init__(
        self,
        executive: ChatModel,
        documents: list[Document],
        cfg: RetrievalConfig,
        chunking: ChunkingConfig | None = None,
        cache_dir: Path | None = None,
    ):
        self.exe = executive
        self.cfg = cfg
        self.index = CorpusIndex(documents, chunking or ChunkingConfig())
        self.cache_dir = cache_dir
        self._retrievers: dict[str, Retriever] = {}

    def retriever(self, name: str) -> Retriever:
        if name not in self._retrievers:
            if name == "bm25":
                self._retrievers[name] = BM25Retriever(self.index.chunks)
            elif name == "dense":
                self._retrievers[name] = DenseRetriever(
                    self.index.chunks, self.cfg.dense_model, self.cfg.dense_device, self.cache_dir
                )
            else:
                raise ValueError(name)
        return self._retrievers[name]

    async def _answer(self, messages: list[dict]) -> tuple[str, str]:
        r = await chat_json(self.exe, messages, temperature=0.0, max_tokens=1024, default={"answer": ""})
        r = r if isinstance(r, dict) else {}
        return str(r.get("answer", "")).strip(), str(r.get("reasoning", ""))

    async def no_context(self, item: EvalItem) -> dict:
        ans, why = await self._answer(P.no_context_answer(item.question))
        return {"answer": ans, "trace": [{"stage": "no_context", "reasoning": why}]}

    async def retrieval(self, item: EvalItem, name: str) -> dict:
        hits = self.retriever(name).search(item.question, self.cfg.top_k)
        ctx = fit_context(hits, self.cfg)
        ans, why = await self._answer(P.rag_answer(item.question, ctx))
        gold = set(item.supporting_doc_ids)
        return {
            "answer": ans,
            "trace": [
                {
                    "stage": name,
                    "reasoning": why,
                    "retrieved": [{"chunk_id": c.id, "title": c.title, "gold": c.doc_id in gold} for c in hits],
                    "used_k": len(ctx),
                }
            ],
        }

    async def perfect(self, item: EvalItem) -> dict:
        passages = [c for d in item.supporting_doc_ids for c in self.index.by_doc.get(d, [])]
        ctx = fit_context(passages, self.cfg)
        ans, why = await self._answer(P.rag_answer(item.question, ctx))
        return {"answer": ans, "trace": [{"stage": "perfect", "reasoning": why, "used_k": len(ctx)}]}
