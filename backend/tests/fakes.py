"""A scripted fake LLM that recognises each MeMo prompt and returns plausible JSON."""

from __future__ import annotations

import json
import re


class FakeLLM:
    def __init__(self, name: str = "fake"):
        self.name = name
        self.calls: list[str] = []

    async def chat(self, messages, *, temperature=0.0, max_tokens=1024, json_mode=False) -> str:
        user = messages[-1]["content"]
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        self.calls.append(user[:60])
        if system.startswith("You are a memory model"):
            return self._memory(user)
        return json.dumps(self._route(user))

    # ---------------------------------------------------------------- memory
    @staticmethod
    def _memory(q: str) -> str:
        ql = q.lower()
        if "unknownthing" in ql:
            return "I don't know."
        if "capital" in ql:
            return "Paris is the capital of France."
        if "eiffel" in ql:
            return "The Eiffel Tower was designed by Gustave Eiffel's company."
        return "Gustave Eiffel"

    # ------------------------------------------------------------- executive
    def _route(self, u: str) -> dict:
        if "EXPLICITLY STATED" in u:
            title = re.search(r"Title: (.*)", u)
            t = title.group(1) if title else "Doc"
            return {
                "qa_pairs": [
                    {"question": f"What is the main subject of the article titled {t}?", "answer": t},
                    {"question": f"Which country is associated with {t}?", "answer": "France"},
                    {"question": "bad", "answer": "too short question is filtered"},
                ]
            }
        if "INFERRED" in u:
            return {
                "qa_pairs": [{"question": "Which city hosts both the Eiffel Tower and the Louvre?", "answer": "Paris"}]
            }
        if "merge each such cluster" in u:
            return {
                "merged_pairs": [
                    {
                        "question": "What links Paris and France in these facts?",
                        "answer": "Paris is the capital of France",
                        "source_ids": [0, 1],
                    }
                ]
            }
        if "SELF-CONTAINMENT and CORRECTNESS" in u:
            ids = [int(i) for i in re.findall(r"^\[(\d+)\]", u, re.MULTILINE)]
            res = []
            for i in ids:
                if i % 3 == 0:
                    res.append({"id": i, "verdict": "keep"})
                elif i % 3 == 1:
                    res.append(
                        {
                            "id": i,
                            "verdict": "rewrite",
                            "question": f"Rewritten question number {i}?",
                            "answer": "Rewritten answer",
                        }
                    )
                else:
                    res.append({"id": i, "verdict": "discard"})
            return {"results": res}
        if "WITHOUT any \\" in u or "was rewritten to be self-contained" in u:
            ids = [int(i) for i in re.findall(r"^\[(\d+)\]", u, re.MULTILINE)]
            return {"results": [{"id": i, "self_contained": True} for i in ids]}
        if "entity-surfacing" in u:
            return {
                "entities": [
                    {
                        "name": "Paris",
                        "pairs": [
                            {"question": "Which city is the capital of France and hosts the Louvre?", "answer": "Paris"}
                        ],
                    }
                ]
            }
        if "CROSS-SET" in u:
            n = u.count("\nSET ")
            return {
                "qa_pairs": [
                    {
                        "type": "converging",
                        "question": f"Which entity is described across {n} related sets?",
                        "answer": "Gustave Eiffel",
                    },
                    {
                        "type": "parallel",
                        "question": f"What do the {n} sets have in common geographically?",
                        "answer": "France",
                    },
                ]
            }
        if "STAGE 1 - GROUNDING" in u:
            return {
                "reasoning": "decompose",
                "sub_questions": ["What is the capital of France?", "Who built the Eiffel Tower?"],
            }
        if "STAGE 2 - ENTITY" in u:
            turn = int(re.search(r"turn (\d+)/", u).group(1))
            if turn == 1:
                return {
                    "status": "searching",
                    "candidates": [{"name": "Gustave Eiffel", "rank": 1}, {"name": "UnknownThing", "rank": 2}],
                    "questions": ["Who designed the Eiffel Tower?", "What is UnknownThing?"],
                }
            return {"status": "confirmed", "confirmed_entity": "Gustave Eiffel", "candidates": []}
        if "STAGE 3 - ANSWER" in u:
            turn = int(re.search(r"turn (\d+)/", u).group(1))
            if turn == 1:
                return {
                    "action": "ask",
                    "known_facts": ["Eiffel designed the tower"],
                    "questions": ["Where was Gustave Eiffel born?"],
                }
            return {"action": "answer", "known_facts": ["Eiffel designed the tower"]}
        if "Write the final answer" in u:
            return {"reasoning": "evidence", "answer": "Gustave Eiffel"}
        if "Either answer now" in u:
            if "Q: " in u.split("MEMORY Q&A SO FAR")[1]:
                return {"action": "answer", "answer": "Gustave Eiffel"}
            return {"action": "ask", "questions": ["Who designed the Eiffel Tower?"]}
        if "PREDICTED ANSWER" in u:
            pred = u.split("PREDICTED ANSWER")[1]
            gold = u.split("GOLD ANSWER(S)")[1].split("PREDICTED ANSWER")[0]
            g = gold.split("\n- ")[1].split("\n")[0].strip().lower() if "\n- " in gold else ""
            return {"reason": "fake", "correct": bool(g) and g in pred.lower()}
        if "CONTEXT" in u or "QUESTION" in u:
            return {"reasoning": "fake", "answer": "Paris"}
        return {}
