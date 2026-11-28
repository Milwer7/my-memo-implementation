"""Reflection QA dataset generation (paper Sec. 4.1, Algorithm 1).

Per chunk c:
    Step 1   Q_dir, Q_indir <- M_gen(c)                (direct + indirect extraction)
    Step 2   Q_mrg <- M_gen(Q_raw);  Q_con = Q_raw ∪ Q_mrg  (consolidation)
    Step 3   Q_ver <- M_gen(Q_con, c)                  (verify self-containment; rewrite/discard)
    Step 4   Q_ent <- M_gen(Q_ver)                     (entity surfacing, facts aggregated per chunk)
Per group G_i:
    Step 5   Q_cross <- M_gen(∪ Q_ver ∪ Q_ent)          (converging clues + parallel properties)
Q_final = Q_ver ∪ Q_ent ∪ Q_cross

Every LLM result is cached on disk, so an interrupted run resumes where it stopped.
Steps can be switched off individually to reproduce the leave-one-out ablation (App. E, Tab. 9).
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from . import prompts as P
from .corpus import Chunk, ChunkingConfig, CorpusIndex, Document, auto_group
from .llm import ChatModel, chat_json
from .storage import read_json, write_json, write_jsonl

log = logging.getLogger(__name__)


class StepToggles(BaseModel):
    s1a_direct: bool = True
    s1b_indirect: bool = True
    s2_consolidate: bool = True
    s3_verify: bool = True
    s4_entities: bool = True
    s5_cross: bool = True


class SynthesisConfig(BaseModel):
    window_words: int = 6400
    overlap_words: int = 640
    steps: StepToggles = Field(default_factory=StepToggles)
    temperature: float = 0.4
    max_tokens: int = 4096
    max_pairs_direct: int = 40
    max_pairs_indirect: int = 20
    max_pairs_merge: int = 15
    consolidate_batch: int = 60  # QA pairs per consolidation call
    verify_batch: int = 25  # QA pairs per verification call
    entity_batch: int = 60  # QA pairs per entity-surfacing call
    pairs_per_entity: int = 3
    # Step 5: "pairwise" = every pair of chunks in a group (O(C^2), as analysed in App. C/D);
    # "group" = one call with all chunks of the group (cheaper, weaker for big groups).
    cross_mode: Literal["pairwise", "group"] = "pairwise"
    cross_pairs_per_set: int = 40  # QA pairs sampled from each chunk as Step-5 input
    cross_max_pairs: int = 15
    max_groups: int | None = None
    auto_group_size: int = 6  # used when the corpus has no groups and no multi-chunk docs
    chunk_concurrency: int = 8
    seed: int = 0


ProgressFn = Callable[[dict[str, Any]], None]

STEP_LABELS = {
    "1a": "Step 1a direct extraction",
    "1b": "Step 1b indirect extraction",
    "2": "Step 2 consolidation",
    "3k": "Step 3 kept",
    "3r": "Step 3 rewritten",
    "4": "Step 4 entity surfacing",
    "5c": "Step 5 converging clues",
    "5p": "Step 5 parallel properties",
}


def _norm_q(q: str) -> str:
    return re.sub(r"\W+", " ", q.lower()).strip()


def _clean_pairs(raw: Any, key: str = "qa_pairs") -> list[dict]:
    """Validate a list of {question, answer} dicts coming from the model."""
    items = raw.get(key, []) if isinstance(raw, dict) else raw if isinstance(raw, list) else []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q, a = str(it.get("question", "")).strip(), str(it.get("answer", "")).strip()
        if len(q) >= 8 and a:
            out.append({**it, "question": q, "answer": a})
    return out


def _batches(xs: list, n: int) -> list[list]:
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def _key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


class SynthesisPipeline:
    def __init__(
        self,
        generator: ChatModel,
        cfg: SynthesisConfig,
        out_dir: Path,
        progress: ProgressFn | None = None,
    ):
        self.gen = generator
        self.cfg = cfg
        self.out_dir = out_dir
        self.progress_fn = progress or (lambda _: None)
        self.state: dict[str, Any] = {
            "phase": "init",
            "chunks_done": 0,
            "chunks_total": 0,
            "groups_done": 0,
            "groups_total": 0,
            "counts": {},
        }

    # ------------------------------------------------------------------ utils
    def _emit(self, **kw: Any) -> None:
        self.state.update(kw)
        self.progress_fn(dict(self.state))

    async def _json(self, messages: list[dict], default: Any) -> Any:
        return await chat_json(
            self.gen,
            messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            default=default,
        )

    # ------------------------------------------------------------- per chunk
    async def _step1(self, c: Chunk) -> tuple[list[dict], list[dict]]:
        s = self.cfg.steps

        async def direct():
            if not s.s1a_direct:
                return []
            r = await self._json(P.step1_direct(c.title, c.text, self.cfg.max_pairs_direct), {})
            return [dict(p, step="1a") for p in _clean_pairs(r)]

        async def indirect():
            if not s.s1b_indirect:
                return []
            r = await self._json(P.step1_indirect(c.title, c.text, self.cfg.max_pairs_indirect), {})
            return [dict(p, step="1b") for p in _clean_pairs(r)]

        return await asyncio.gather(direct(), indirect())

    async def _step2(self, raw: list[dict]) -> list[dict]:
        if not self.cfg.steps.s2_consolidate or len(raw) < 2:
            return []

        async def one(batch: list[dict]) -> list[dict]:
            r = await self._json(P.step2_consolidate(batch, self.cfg.max_pairs_merge), {})
            return [
                {"question": p["question"], "answer": p["answer"], "step": "2"} for p in _clean_pairs(r, "merged_pairs")
            ]

        res = await asyncio.gather(*(one(b) for b in _batches(raw, self.cfg.consolidate_batch)))
        return [p for r in res for p in r]

    async def _step3(self, c: Chunk, con: list[dict]) -> list[dict]:
        if not self.cfg.steps.s3_verify:
            return con

        async def one(batch: list[dict]) -> tuple[list[dict], list[dict]]:
            r = await self._json(P.step3_verify(c.title, c.text, batch), {"results": []})
            verdicts = {}
            for it in r.get("results", []) if isinstance(r, dict) else []:
                try:
                    verdicts[int(it.get("id"))] = it
                except (TypeError, ValueError):
                    continue
            kept, rewritten = [], []
            for i, p in enumerate(batch):
                v = verdicts.get(i)
                if v is None:  # model skipped it: treat as unverified -> discard
                    continue
                verdict = str(v.get("verdict", "")).lower()
                if verdict == "keep":
                    kept.append(dict(p, step=p["step"], verified="kept"))
                elif verdict == "rewrite" and v.get("question") and v.get("answer"):
                    rewritten.append(
                        {
                            "question": str(v["question"]).strip(),
                            "answer": str(v["answer"]).strip(),
                            "step": p["step"],
                            "verified": "rewritten",
                        }
                    )
            return kept, rewritten

        res = await asyncio.gather(*(one(b) for b in _batches(con, self.cfg.verify_batch)))
        kept = [p for k, _ in res for p in k]
        rewritten = [p for _, r in res for p in r]

        # Re-check rewritten pairs without the source; those still ambiguous are discarded.
        async def recheck(batch: list[dict]) -> list[dict]:
            r = await self._json(P.step3_recheck(batch), {"results": []})
            ok = set()
            for it in r.get("results", []) if isinstance(r, dict) else []:
                try:
                    if it.get("self_contained") is True:
                        ok.add(int(it.get("id")))
                except (TypeError, ValueError):
                    continue
            return [p for i, p in enumerate(batch) if i in ok]

        res2 = await asyncio.gather(*(recheck(b) for b in _batches(rewritten, self.cfg.verify_batch)))
        return kept + [p for r in res2 for p in r]

    async def _step4(self, ver: list[dict]) -> list[dict]:
        if not self.cfg.steps.s4_entities or not ver:
            return []

        async def one(batch: list[dict]) -> list[dict]:
            r = await self._json(P.step4_entities(batch, self.cfg.pairs_per_entity), {"entities": []})
            out = []
            for ent in r.get("entities", []) if isinstance(r, dict) else []:
                if not isinstance(ent, dict):
                    continue
                name = str(ent.get("name", "")).strip()
                for p in _clean_pairs(ent.get("pairs", []), key="pairs"):
                    out.append({"question": p["question"], "answer": p["answer"], "step": "4", "entity": name})
            return out

        res = await asyncio.gather(*(one(b) for b in _batches(ver, self.cfg.entity_batch)))
        return [p for r in res for p in r]

    def _chunk_cache(self, c: Chunk) -> Path:
        return self.out_dir / "chunks" / f"{_key(c.id, c.text)}.json"

    async def process_chunk(self, c: Chunk) -> dict[str, list[dict]]:
        path = self._chunk_cache(c)
        cached = read_json(path)
        steps_sig = self.cfg.steps.model_dump()
        if cached and cached.get("steps") == steps_sig:
            return cached["data"]
        q_dir, q_indir = await self._step1(c)
        q_raw = q_dir + q_indir
        q_mrg = await self._step2(q_raw)
        q_con = q_raw + q_mrg
        q_ver = await self._step3(c, q_con)
        q_ent = await self._step4(q_ver)
        data = {"raw": q_raw, "merged": q_mrg, "ver": q_ver, "ent": q_ent}
        write_json(path, {"chunk_id": c.id, "doc_id": c.doc_id, "steps": steps_sig, "data": data})
        return data

    # ------------------------------------------------------------- per group
    async def process_unit_set(self, ids: tuple[str, ...], sets: list[list[dict]]) -> list[dict]:
        path = self.out_dir / "cross" / f"{_key(*ids)}.json"
        cached = read_json(path)
        if cached is not None:
            return cached["pairs"]
        if sum(1 for s in sets if s) < 2:
            pairs: list[dict] = []
        else:
            r = await self._json(P.step5_cross(sets, self.cfg.cross_max_pairs), {})
            pairs = []
            for p in _clean_pairs(r):
                t = str(p.get("type", "")).lower()
                pairs.append(
                    {"question": p["question"], "answer": p["answer"], "step": "5p" if t.startswith("par") else "5c"}
                )
        write_json(path, {"units": list(ids), "pairs": pairs})
        return pairs

    # ------------------------------------------------------------------ main
    async def run(self, documents: list[Document], doc_groups: list[list[str]]) -> dict[str, Any]:
        cfg = self.cfg
        index = CorpusIndex(documents, ChunkingConfig(cfg.window_words, cfg.overlap_words))
        if not doc_groups and all(len(cs) == 1 for cs in index.by_doc.values()):
            doc_groups = auto_group(documents, cfg.auto_group_size)
        groups = index.chunk_groups(doc_groups)
        if cfg.max_groups is not None:
            groups = groups[: cfg.max_groups]

        # Steps 1-4 per chunk
        self._emit(phase="chunks", chunks_total=len(index.chunks), groups_total=len(groups))
        per_chunk: dict[str, dict[str, list[dict]]] = {}
        sem = asyncio.Semaphore(cfg.chunk_concurrency)

        async def run_chunk(c: Chunk):
            async with sem:
                return c, await self.process_chunk(c)

        done = 0
        for fut in asyncio.as_completed([run_chunk(c) for c in index.chunks]):
            c, data = await fut
            per_chunk[c.id] = data
            done += 1
            self._emit(chunks_done=done, counts=self._count(per_chunk, []))

        # Step 5 per group
        cross: list[dict] = []
        if cfg.steps.s5_cross and groups:
            self._emit(phase="cross")
            rng = random.Random(cfg.seed)
            unit_pairs: dict[str, list[dict]] = {}
            for cid, d in per_chunk.items():
                pool = d["ver"] + d["ent"]
                unit_pairs[cid] = rng.sample(pool, min(len(pool), cfg.cross_pairs_per_set))

            jobs: dict[tuple[str, ...], None] = {}
            for g in groups:
                if cfg.cross_mode == "pairwise":
                    for a, b in itertools.combinations(sorted(g), 2):
                        jobs[(a, b)] = None
                else:
                    jobs[tuple(sorted(g))] = None
            self._emit(groups_total=len(jobs))
            gsem = asyncio.Semaphore(cfg.chunk_concurrency)

            async def run_set(ids):
                async with gsem:
                    return await self.process_unit_set(ids, [unit_pairs.get(i, []) for i in ids])

            gdone = 0
            for fut in asyncio.as_completed([run_set(ids) for ids in jobs]):
                cross.extend(await fut)
                gdone += 1
                self._emit(groups_done=gdone, counts=self._count(per_chunk, cross))

        # Q_final = Q_ver ∪ Q_ent ∪ Q_cross (deduplicated on the normalised question)
        final, seen = [], set()
        for cid, d in per_chunk.items():
            for p in d["ver"] + d["ent"]:
                k = _norm_q(p["question"])
                if k not in seen:
                    seen.add(k)
                    final.append({**p, "chunk_id": cid})
        for p in cross:
            k = _norm_q(p["question"])
            if k not in seen:
                seen.add(k)
                final.append(p)

        write_jsonl(self.out_dir / "qa_final.jsonl", final)
        stats = {
            "n_documents": len(documents),
            "n_chunks": len(index.chunks),
            "n_groups": len(groups),
            "n_cross_jobs": self.state.get("groups_total", 0),
            "n_final": len(final),
            "by_step": dict(Counter(p["step"] for p in final)),
            "generation_counts": self._count(per_chunk, cross),
            "config": cfg.model_dump(),
        }
        write_json(self.out_dir / "stats.json", stats)
        self._emit(phase="done", counts=stats["generation_counts"])
        return stats

    @staticmethod
    def _count(per_chunk: dict[str, dict[str, list[dict]]], cross: list[dict]) -> dict[str, int]:
        c: Counter = Counter()
        for d in per_chunk.values():
            c["raw"] += len(d["raw"])
            c["merged"] += len(d["merged"])
            c["verified"] += len(d["ver"])
            c["entity"] += len(d["ent"])
        c["cross"] = len(cross)
        return dict(c)
