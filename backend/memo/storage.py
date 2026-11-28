"""File-based project storage. One directory per project under ``<data_dir>/projects``.

Layout::

    projects/<pid>/
        project.json        name, description, active memory model
        documents.jsonl     corpus D
        groups.json         document groups G (list of lists of doc ids)
        eval_set.jsonl      evaluation questions Q
        synthesis/          per-chunk caches, qa_final.jsonl, stats.json
        models/<run>/       Memory-model training runs (checkpoints, metrics.jsonl)
        evals/<eid>.json    evaluation results
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .corpus import Document, EvalItem


class MemoryModelRef(BaseModel):
    """Which served model acts as this project's Memory model at inference time."""

    base_url: str | None = None  # None -> global settings.memory
    model: str | None = None
    checkpoint_path: str | None = None  # informational: what was deployed


class ProjectMeta(BaseModel):
    id: str
    name: str
    description: str = ""
    created_at: float
    memory: MemoryModelRef = MemoryModelRef()


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:10]}"


def write_jsonl(path: Path, rows: Iterable[dict | BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.model_dump() if isinstance(r, BaseModel) else r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


class Project:
    def __init__(self, root: Path):
        self.root = root

    # ---- metadata -------------------------------------------------------------
    @property
    def id(self) -> str:
        return self.root.name

    @property
    def meta(self) -> ProjectMeta:
        return ProjectMeta(**read_json(self.root / "project.json"))

    def save_meta(self, meta: ProjectMeta) -> None:
        write_json(self.root / "project.json", meta.model_dump())

    # ---- corpus ---------------------------------------------------------------
    @property
    def documents_path(self) -> Path:
        return self.root / "documents.jsonl"

    def documents(self) -> list[Document]:
        return [Document(**r) for r in read_jsonl(self.documents_path)]

    def save_documents(self, docs: list[Document]) -> None:
        write_jsonl(self.documents_path, docs)

    def add_documents(self, docs: list[Document]) -> int:
        existing = {d.id: d for d in self.documents()}
        for d in docs:
            existing[d.id] = d
        self.save_documents(list(existing.values()))
        return len(docs)

    def groups(self) -> list[list[str]]:
        return read_json(self.root / "groups.json", [])

    def save_groups(self, groups: list[list[str]]) -> None:
        write_json(self.root / "groups.json", groups)

    def eval_set(self) -> list[EvalItem]:
        return [EvalItem(**r) for r in read_jsonl(self.root / "eval_set.jsonl")]

    def save_eval_set(self, items: list[EvalItem]) -> None:
        write_jsonl(self.root / "eval_set.jsonl", items)

    # ---- synthesis / models / evals -------------------------------------------
    @property
    def synthesis_dir(self) -> Path:
        return self.root / "synthesis"

    @property
    def qa_final_path(self) -> Path:
        return self.synthesis_dir / "qa_final.jsonl"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def evals_dir(self) -> Path:
        return self.root / "evals"

    def model_runs(self) -> list[dict]:
        runs = []
        if not self.models_dir.exists():
            return runs
        for d in sorted(self.models_dir.iterdir()):
            if not d.is_dir():
                continue
            cfg = read_json(d / "run_config.json", {})
            metrics = list(read_jsonl(d / "metrics.jsonl"))
            ckpts = sorted(
                (str(p) for p in d.glob("checkpoint-*") if p.is_dir()),
                key=lambda s: int(s.rsplit("-", 1)[-1]),
            )
            final = d / "final"
            runs.append(
                dict(
                    run_id=d.name,
                    config=cfg,
                    status=read_json(d / "status.json", {}),
                    checkpoints=ckpts + ([str(final)] if final.exists() else []),
                    metrics=metrics[-2000:],
                )
            )
        return runs

    def evaluations(self) -> list[dict]:
        out = []
        if self.evals_dir.exists():
            for p in sorted(self.evals_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                data = read_json(p, {})
                out.append({k: data.get(k) for k in ("id", "created_at", "config", "summary", "status")})
        return out

    def evaluation(self, eid: str) -> dict | None:
        if not _SAFE_ID.match(eid):
            return None
        return read_json(self.evals_dir / f"{eid}.json")


class Store:
    def __init__(self, data_dir: Path):
        self.root = data_dir / "projects"
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[ProjectMeta]:
        metas = []
        for d in self.root.iterdir():
            if (d / "project.json").exists():
                metas.append(Project(d).meta)
        return sorted(metas, key=lambda m: m.created_at, reverse=True)

    def create(self, name: str, description: str = "") -> Project:
        pid = new_id("p_")
        p = Project(self.root / pid)
        p.root.mkdir(parents=True)
        p.save_meta(ProjectMeta(id=pid, name=name, description=description, created_at=time.time()))
        return p

    def get(self, pid: str) -> Project | None:
        if not _SAFE_ID.match(pid):
            return None
        d = self.root / pid
        return Project(d) if (d / "project.json").exists() else None

    def delete(self, pid: str) -> bool:
        p = self.get(pid)
        if not p:
            return False
        shutil.rmtree(p.root)
        return True
