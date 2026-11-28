"""Inference-time integration: the Executive queries the Memory model (paper Sec. 4.4, App. J).

Three protocols are implemented so the App. J.2 ablation (Tab. 16) can be reproduced:

- ``structured``   Stage 1 grounding -> Stage 2 entity identification -> Stage 3 answer seeking
                   -> final synthesis, with the helper functions from Tab. 15
                   (uncertainty-streak tracker, best-candidate fallback, entity pivot correction).
- ``unstructured`` iterative: the Executive sees the full Q/A history and either answers or asks a
                   new batch, for up to T interactions.
- ``single``       one batch of sub-questions, uncertain replies dropped, then synthesis.

An "interaction" is one Executive call plus the Memory replies to the questions it emitted.
Default budgets and temperatures follow App. J.1 / Tab. 14.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal

from pydantic import BaseModel

from . import prompts as P
from .llm import ChatModel, chat_json


class ProtocolConfig(BaseModel):
    mode: Literal["structured", "unstructured", "single"] = "structured"
    stage1_budget: int = 1
    stage2_budget: int = 7
    stage3_budget: int = 8
    unstructured_budget: int = 15
    max_queries_per_turn: int = 5
    max_grounding_queries: int = 8
    # Tab. 14
    t_exec_stage1: float = 0.4
    t_mem_stage1: float = 0.1
    t_exec_stage2: float = 0.4
    t_mem_stage2: float = 0.1
    t_exec_stage3: float = 1.0
    t_mem_stage3: float = 0.3
    t_exec_final: float = 0.3
    memory_max_tokens: int = 192
    executive_max_tokens: int = 1536


_UNCERTAIN = re.compile(
    r"\b(i (do not|don't|cannot|can't) (know|recall|find|determine)|not sure|unsure|unknown|"
    r"no (information|record|data|knowledge)|cannot (be )?(determined|answered)|unclear|"
    r"not (mentioned|specified|provided|available)|i'm not aware|there is no)\b",
    re.IGNORECASE,
)


def is_uncertain(answer: str) -> bool:
    return not answer.strip() or bool(_UNCERTAIN.search(answer))


def _as_list(x: Any, limit: int) -> list[str]:
    if not isinstance(x, list):
        return []
    out = [str(q).strip() for q in x if isinstance(q, (str, int, float)) and str(q).strip()]
    return list(dict.fromkeys(out))[:limit]  # dedupe, keep order


class MemoProtocol:
    def __init__(self, executive: ChatModel, memory: ChatModel, cfg: ProtocolConfig | None = None):
        self.exe = executive
        self.mem = memory
        self.cfg = cfg or ProtocolConfig()

    # ---------------------------------------------------------------- helpers
    async def ask_memory(self, questions: list[str], temperature: float) -> list[dict]:
        """Each sub-question is answered independently, without shared context."""

        async def one(q: str) -> dict:
            try:
                a = await self.mem.chat(
                    P.memory_messages(q), temperature=temperature, max_tokens=self.cfg.memory_max_tokens
                )
            except Exception as exc:  # a dead memory server should not kill the whole run
                a = f"[memory error: {exc}]"
            return {"question": q, "answer": a.strip(), "uncertain": is_uncertain(a)}

        return list(await asyncio.gather(*(one(q) for q in questions)))

    async def _exec(self, messages: list[dict], temperature: float, default: dict) -> dict:
        r = await chat_json(
            self.exe,
            messages,
            temperature=temperature,
            max_tokens=self.cfg.executive_max_tokens,
            default=default,
        )
        return r if isinstance(r, dict) else default

    async def _synthesize(self, question, entity, confirmed, evidence, facts, trace) -> str:
        r = await self._exec(
            P.final_synthesis(question, entity, confirmed, evidence, facts),
            self.cfg.t_exec_final,
            {"answer": ""},
        )
        answer = str(r.get("answer", "")).strip()
        trace.append({"stage": "final", "reasoning": r.get("reasoning", ""), "answer": answer})
        return answer

    # ------------------------------------------------------------- protocols
    async def answer(self, question: str) -> dict:
        trace: list[dict] = []
        if self.cfg.mode == "single":
            ans = await self._single(question, trace)
        elif self.cfg.mode == "unstructured":
            ans = await self._unstructured(question, trace)
        else:
            ans = await self._structured(question, trace)
        n_mem = sum(len(t.get("memory", [])) for t in trace)
        return {
            "answer": ans,
            "trace": trace,
            "memory_calls": n_mem,
            "executive_calls": sum(1 for t in trace if t.get("stage") != "entity_fallback"),
        }

    async def _grounding(self, question: str, trace: list[dict]) -> list[dict]:
        c = self.cfg
        grounding: list[dict] = []
        for _ in range(c.stage1_budget):
            r = await self._exec(
                P.stage1_grounding(question, c.max_grounding_queries), c.t_exec_stage1, {"sub_questions": [question]}
            )
            qs = _as_list(r.get("sub_questions"), c.max_grounding_queries) or [question]
            replies = await self.ask_memory(qs, c.t_mem_stage1)
            grounding += replies
            trace.append({"stage": "grounding", "reasoning": r.get("reasoning", ""), "memory": replies})
        return grounding

    async def _single(self, question: str, trace: list[dict]) -> str:
        grounding = await self._grounding(question, trace)
        kept = [g for g in grounding if not g["uncertain"]]
        return await self._synthesize(question, None, False, kept, [], trace)

    async def _unstructured(self, question: str, trace: list[dict]) -> str:
        c = self.cfg
        log: list[dict] = []
        for turn in range(1, c.unstructured_budget + 1):
            r = await self._exec(
                P.unstructured_turn(question, log, turn, c.unstructured_budget, c.max_queries_per_turn),
                c.t_exec_stage3,
                {"action": "ask", "questions": [question]},
            )
            qs = _as_list(r.get("questions"), c.max_queries_per_turn)
            if str(r.get("action")) == "answer" or not qs:
                if r.get("answer"):
                    trace.append(
                        {
                            "stage": "unstructured",
                            "turn": turn,
                            "reasoning": r.get("reasoning", ""),
                            "memory": [],
                            "answer": str(r["answer"]),
                        }
                    )
                break
            replies = await self.ask_memory(qs, c.t_mem_stage3)
            log += replies
            trace.append(
                {"stage": "unstructured", "turn": turn, "reasoning": r.get("reasoning", ""), "memory": replies}
            )
        return await self._synthesize(question, None, False, log, [], trace)

    async def _structured(self, question: str, trace: list[dict]) -> str:
        c = self.cfg
        # ---- Stage 1: grounding
        grounding = await self._grounding(question, trace)

        # ---- Stage 2: entity identification
        entity_log: list[dict] = []
        candidates: list[dict] = []
        streaks: dict[str, int] = {}  # helper: uncertain-answer streak per candidate
        entity: str | None = None
        confirmed = False
        status = "searching"
        for turn in range(1, c.stage2_budget + 1):
            r = await self._exec(
                P.stage2_entity(
                    question, grounding, entity_log, candidates, streaks, turn, c.stage2_budget, c.max_queries_per_turn
                ),
                c.t_exec_stage2,
                {"status": "no_candidates"},
            )
            status = str(r.get("status", "searching"))
            cands = r.get("candidates")
            if isinstance(cands, list):
                parsed = []
                for i, x in enumerate(cands):
                    if isinstance(x, dict) and x.get("name"):
                        try:
                            rank = int(x.get("rank", i + 1))
                        except (TypeError, ValueError):
                            rank = i + 1
                        parsed.append({"name": str(x["name"]).strip(), "rank": rank, "order": i})
                    elif isinstance(x, str) and x.strip():
                        parsed.append({"name": x.strip(), "rank": i + 1, "order": i})
                if parsed:
                    candidates = parsed
            step = {
                "stage": "entity",
                "turn": turn,
                "status": status,
                "reasoning": r.get("reasoning", ""),
                "candidates": candidates,
                "memory": [],
            }
            if status == "confirmed" and r.get("confirmed_entity"):
                entity, confirmed = str(r["confirmed_entity"]).strip(), True
                trace.append(step)
                break
            if status in ("not_applicable", "no_candidates"):
                trace.append(step)
                break
            qs = _as_list(r.get("questions"), c.max_queries_per_turn)
            if not qs:
                trace.append(step)
                break
            replies = await self.ask_memory(qs, c.t_mem_stage2)
            entity_log += replies
            step["memory"] = replies
            for rep in replies:  # attribute uncertain replies to the candidates they mention
                if rep["uncertain"]:
                    for cand in candidates:
                        if cand["name"].lower() in rep["question"].lower():
                            streaks[cand["name"]] = streaks.get(cand["name"], 0) + 1
            trace.append(step)

        if entity is None and candidates and status != "not_applicable":
            # helper: best-candidate fallback (highest rank; ties -> production order)
            best = sorted(candidates, key=lambda x: (x["rank"], x["order"]))[0]
            entity, confirmed = best["name"], False
            trace.append({"stage": "entity_fallback", "entity": entity, "memory": []})

        if entity is None and status == "no_candidates":
            # Paper: if no candidates are identified, Stage 3 is skipped and the answer is
            # synthesised from the grounding responses alone.
            return await self._synthesize(question, None, False, grounding + entity_log, [], trace)

        # ---- Stage 3: answer seeking
        seek_log: list[dict] = []
        facts: list[str] = []
        for turn in range(1, c.stage3_budget + 1):
            r = await self._exec(
                P.stage3_seek(
                    question,
                    entity,
                    confirmed,
                    grounding,
                    entity_log,
                    seek_log,
                    facts,
                    turn,
                    c.stage3_budget,
                    c.max_queries_per_turn,
                ),
                c.t_exec_stage3,
                {"action": "answer"},
            )
            if isinstance(r.get("known_facts"), list):
                facts = [str(f) for f in r["known_facts"] if str(f).strip()][:30]
            step: dict[str, Any] = {"stage": "seek", "turn": turn, "reasoning": r.get("reasoning", ""), "memory": []}
            pivot = r.get("pivot_entity")
            if pivot and str(pivot).strip() and str(pivot).strip() != entity:
                # helper: entity pivot correction -> overwrite and mark unconfirmed
                step["pivot"] = {"from": entity, "to": str(pivot).strip()}
                entity, confirmed = str(pivot).strip(), False
            qs = _as_list(r.get("questions"), c.max_queries_per_turn)
            if str(r.get("action")) == "answer" or not qs:
                trace.append(step)
                break
            replies = await self.ask_memory(qs, c.t_mem_stage3)
            seek_log += replies
            step["memory"] = replies
            trace.append(step)

        evidence = grounding + entity_log + seek_log
        return await self._synthesize(question, entity, confirmed, evidence, facts, trace)
