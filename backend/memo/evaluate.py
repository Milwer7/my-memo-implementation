"""Evaluation runner: methods × runs × questions, binary LLM-judge accuracy, mean ± std.

Paper Sec. 5: binary accuracy judged by an LLM (Gemini-2.5-Flash-Lite via DeepEval), mean ± std
over 3 runs. Here the judge is any configured local model.
"""

from __future__ import annotations

import asyncio
import re
import statistics
import string
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from . import prompts as P
from .baselines import BaselineRunner
from .config import RetrievalConfig
from .corpus import ChunkingConfig, Document, EvalItem
from .llm import ChatModel, chat_json
from .protocol import MemoProtocol, ProtocolConfig
from .storage import write_json

METHODS = {
    "memo": "MeMo (structured multi-turn)",
    "memo_unstructured": "MeMo (unstructured multi-turn)",
    "memo_single": "MeMo (single turn)",
    "no_context": "No context",
    "bm25": "BM25 RAG",
    "dense": "Dense RAG",
    "perfect": "Perfect retrieval (upper bound)",
}


class EvalConfig(BaseModel):
    methods: list[str] = Field(default_factory=lambda: ["no_context", "bm25", "memo"])
    n_runs: int = 1
    limit: int | None = None
    concurrency: int = 4
    protocol: ProtocolConfig = Field(default_factory=ProtocolConfig)
    window_words: int = 6400
    overlap_words: int = 640


def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: list[str]) -> bool:
    p = _normalize(pred)
    return any(p == _normalize(g) for g in golds)


def contains_match(pred: str, golds: list[str]) -> bool:
    p = _normalize(pred)
    return any(_normalize(g) and _normalize(g) in p for g in golds)


async def judge_answer(judge: ChatModel, item: EvalItem, pred: str) -> tuple[bool, str]:
    if not pred.strip():
        return False, "empty prediction"
    if exact_match(pred, item.answers):
        return True, "exact match"
    r = await chat_json(
        judge,
        P.judge(item.question, item.answers, pred),
        temperature=0.0,
        max_tokens=256,
        default={"correct": False, "reason": "judge failed"},
    )
    r = r if isinstance(r, dict) else {}
    correct = r.get("correct")
    if isinstance(correct, str):
        correct = correct.strip().lower() in ("true", "yes", "1")
    return bool(correct), str(r.get("reason", ""))


def summarize(results: list[dict], methods: list[str], n_runs: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in methods:
        per_run = []
        for r in range(n_runs):
            rows = [x for x in results if x["method"] == m and x["run"] == r]
            if rows:
                per_run.append(100.0 * sum(x["correct"] for x in rows) / len(rows))
        rows_all = [x for x in results if x["method"] == m]
        out[m] = {
            "label": METHODS.get(m, m),
            "n": len(rows_all),
            "accuracy_per_run": per_run,
            "mean": statistics.fmean(per_run) if per_run else None,
            "std": statistics.stdev(per_run) if len(per_run) > 1 else 0.0,
            "exact_match": (100.0 * sum(x["em"] for x in rows_all) / len(rows_all)) if rows_all else None,
            "avg_memory_calls": (
                statistics.fmean(x.get("memory_calls", 0) for x in rows_all)
                if rows_all and m.startswith("memo")
                else None
            ),
            "avg_latency_s": statistics.fmean(x["latency_s"] for x in rows_all) if rows_all else None,
        }
    return out


class Evaluator:
    def __init__(
        self,
        executive: ChatModel,
        memory: ChatModel,
        judge: ChatModel,
        documents: list[Document],
        retrieval_cfg: RetrievalConfig,
        cfg: EvalConfig,
        cache_dir: Path | None = None,
    ):
        self.cfg = cfg
        self.judge = judge
        self.exe = executive
        self.memory = memory
        unknown = [m for m in cfg.methods if m not in METHODS]
        if unknown:
            raise ValueError(f"unknown methods: {unknown}")
        self.baselines = BaselineRunner(
            executive, documents, retrieval_cfg, ChunkingConfig(cfg.window_words, cfg.overlap_words), cache_dir
        )

    def _protocol(self, mode: str) -> MemoProtocol:
        return MemoProtocol(self.exe, self.memory, self.cfg.protocol.model_copy(update={"mode": mode}))

    async def run_method(self, method: str, item: EvalItem) -> dict:
        if method == "memo":
            return await self._protocol("structured").answer(item.question)
        if method == "memo_unstructured":
            return await self._protocol("unstructured").answer(item.question)
        if method == "memo_single":
            return await self._protocol("single").answer(item.question)
        if method == "no_context":
            return await self.baselines.no_context(item)
        if method in ("bm25", "dense"):
            return await self.baselines.retrieval(item, method)
        if method == "perfect":
            return await self.baselines.perfect(item)
        raise ValueError(method)

    async def run(
        self,
        items: list[EvalItem],
        out_path: Path,
        meta: dict,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        cfg = self.cfg
        items = items[: cfg.limit] if cfg.limit else items
        tasks = [(m, r, it) for r in range(cfg.n_runs) for m in cfg.methods for it in items]
        results: list[dict] = []
        sem = asyncio.Semaphore(cfg.concurrency)
        progress = progress or (lambda _: None)
        last_save = 0.0

        def save(status: str) -> dict:
            doc = {
                **meta,
                "status": status,
                "config": cfg.model_dump(),
                "summary": summarize(results, cfg.methods, cfg.n_runs),
                "results": results,
                "n_total": len(tasks),
            }
            write_json(out_path, doc)
            return doc

        if any(m == "dense" for m in cfg.methods):  # build the index once, off the event loop
            await asyncio.to_thread(self.baselines.retriever, "dense")

        async def one(method: str, run: int, item: EvalItem) -> dict:
            async with sem:
                t0 = time.perf_counter()
                try:
                    out = await self.run_method(method, item)
                    err = None
                except Exception as exc:  # keep going, count as wrong
                    out, err = {"answer": "", "trace": []}, str(exc)
                pred = out.get("answer", "")
                correct, reason = await judge_answer(self.judge, item, pred) if not err else (False, err)
                return {
                    "method": method,
                    "run": run,
                    "id": item.id,
                    "question": item.question,
                    "gold": item.answers,
                    "prediction": pred,
                    "correct": correct,
                    "em": exact_match(pred, item.answers),
                    "judge_reason": reason,
                    "error": err,
                    "memory_calls": out.get("memory_calls", 0),
                    "trace": out.get("trace", []),
                    "latency_s": round(time.perf_counter() - t0, 2),
                }

        for fut in asyncio.as_completed([one(*t) for t in tasks]):
            results.append(await fut)
            progress(
                {"done": len(results), "total": len(tasks), "summary": summarize(results, cfg.methods, cfg.n_runs)}
            )
            if time.time() - last_save > 10:
                save("running")
                last_save = time.time()
        return save("completed")
