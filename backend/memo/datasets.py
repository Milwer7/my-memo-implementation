"""Benchmark loaders that build (documents, groups, eval set) the way paper App. D describes.

MuSiQue: evidence documents = the supporting paragraphs of each sampled question; negatives =
non-supporting paragraphs of the same question, up to ``negatives_ratio`` × #evidence per question
(paper: ratio 1, i.e. as many negatives as evidence docs). Each question defines one document
group (its evidence + negatives), giving group sizes of 4-8 as in Tab. 8.

Input: the official MuSiQue jsonl (``musique_ans_v1.0_dev.jsonl``) or a Hugging Face dataset
with the same fields (default ``bdsaglam/musique``, config ``answerable``, split ``validation``).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable
from pathlib import Path

from .corpus import Document, EvalItem


def _doc_id(title: str, text: str) -> str:
    return "mq_" + hashlib.sha1(f"{title}\x1f{text}".encode()).hexdigest()[:12]


def _load_rows(source: str, split: str, config: str | None) -> Iterable[dict]:
    p = Path(source)
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    from datasets import load_dataset  # optional dependency

    ds = load_dataset(source, config, split=split) if config else load_dataset(source, split=split)
    yield from ds


def load_musique(
    source: str = "bdsaglam/musique",
    split: str = "validation",
    config: str | None = "answerable",
    n_questions: int = 100,
    negatives_ratio: float = 1.0,
    seed: int = 0,
) -> tuple[list[Document], list[list[str]], list[EvalItem]]:
    rows = [r for r in _load_rows(source, split, config) if r.get("answerable", True)]
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:n_questions]

    docs: dict[str, Document] = {}
    groups: list[list[str]] = []
    items: list[EvalItem] = []
    for r in rows:
        paras = r["paragraphs"]
        evidence = [p for p in paras if p.get("is_supporting")]
        negatives = [p for p in paras if not p.get("is_supporting")]
        rng.shuffle(negatives)
        negatives = negatives[: int(round(len(evidence) * negatives_ratio))]
        ev_ids, group = [], []
        for p in evidence + negatives:
            did = _doc_id(p["title"], p["paragraph_text"])
            docs.setdefault(
                did, Document(id=did, title=p["title"], text=p["paragraph_text"], meta={"source": "musique"})
            )
            group.append(did)
            if p.get("is_supporting"):
                ev_ids.append(did)
        groups.append(group)
        answers = [r["answer"]] + [a for a in r.get("answer_aliases", []) or [] if a]
        items.append(EvalItem(id=str(r["id"]), question=r["question"], answers=answers, supporting_doc_ids=ev_ids))
    return list(docs.values()), groups, items


def documents_from_upload(filename: str, content: bytes) -> list[Document]:
    """.txt/.md -> one document; .jsonl -> one document per line ({id?, title?, text})."""
    name = Path(filename).name
    text = content.decode("utf-8", errors="replace")
    if name.endswith(".jsonl"):
        out = []
        for line in text.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            body = r.get("text") or r.get("content") or r.get("paragraph_text") or ""
            title = r.get("title", "")
            did = str(r.get("id") or _doc_id(title, body))
            out.append(Document(id=_safe(did), title=title, text=body, meta={"file": name}))
        return out
    stem = Path(name).stem
    return [
        Document(
            id=_safe(f"{stem}_{hashlib.sha1(content).hexdigest()[:8]}"), title=stem, text=text, meta={"file": name}
        )
    ]


def eval_items_from_jsonl(content: bytes) -> list[EvalItem]:
    """Each line: {id?, question, answer | answers, supporting_doc_ids?}."""
    items = []
    for i, line in enumerate(content.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        answers = r.get("answers") or ([r["answer"]] if r.get("answer") else [])
        if isinstance(answers, str):
            answers = [answers]
        items.append(
            EvalItem(
                id=str(r.get("id", i)),
                question=r["question"],
                answers=answers,
                supporting_doc_ids=r.get("supporting_doc_ids", []),
            )
        )
    return items


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", s)[:80]
