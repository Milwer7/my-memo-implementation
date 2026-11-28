"""FastAPI backend for MeMo.

uvicorn memo.api.main:app --reload --port 8080
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .. import __version__
from ..config import get_settings, public_settings, update_settings
from ..corpus import ChunkingConfig, CorpusIndex, Document, EvalItem
from ..datasets import documents_from_upload, eval_items_from_jsonl, load_musique
from ..evaluate import METHODS, EvalConfig, Evaluator
from ..jobs import Job, JobManager, MemoryServer, python_for_subprocess, tail_file
from ..llm import ChatModel, build_models, check_endpoint, endpoint_chain, make_model, unload_ollama
from ..protocol import MemoProtocol, ProtocolConfig
from ..storage import Project, Store, new_id, read_json, read_jsonl, write_json
from ..synthesis import STEP_LABELS, SynthesisConfig, SynthesisPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class State:
    store: Store
    jobs: JobManager
    memory_server: MemoryServer


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    state.store = Store(s.data_dir)
    state.jobs = JobManager(s.data_dir)
    state.memory_server = MemoryServer(s.data_dir)
    yield
    await state.memory_server.stop()


app = FastAPI(title="MeMo backend", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def project_or_404(pid: str) -> Project:
    p = state.store.get(pid)
    if not p:
        raise HTTPException(404, "project not found")
    return p


def memory_model_for(p: Project) -> ChatModel:
    """The project's Memory model: its own endpoint if set, else the global one."""
    s = get_settings()
    ref = p.meta.memory
    cfg = s.memory
    if ref.base_url or ref.model:
        cfg = cfg.model_copy(update={k: v for k, v in {"base_url": ref.base_url, "model": ref.model}.items() if v})
    return make_model(cfg)


# ------------------------------------------------------------------ settings / health
@app.get("/api/settings")
def get_settings_route() -> dict:
    return public_settings(get_settings())


@app.put("/api/settings")
def put_settings(body: dict) -> dict:
    try:
        return public_settings(update_settings(body))
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/health")
async def health() -> dict:
    s = get_settings()
    roles = ("generator", "executive", "memory", "judge")
    checks = await asyncio.gather(*(check_endpoint(getattr(s, r)) for r in roles))
    return {
        "version": __version__,
        "endpoints": dict(zip(roles, checks, strict=True)),
        "memory_server": state.memory_server.status(),
    }


@app.get("/api/meta")
def meta() -> dict:
    return {
        "methods": METHODS,
        "step_labels": STEP_LABELS,
        "defaults": {
            "synthesis": SynthesisConfig().model_dump(),
            "protocol": ProtocolConfig().model_dump(),
            "evaluation": EvalConfig().model_dump(),
            "training": TrainRequest().model_dump(),
        },
    }


# ------------------------------------------------------------------ projects
class ProjectCreate(BaseModel):
    name: str
    description: str = ""


def project_summary(p: Project) -> dict:
    docs = p.documents()
    stats = read_json(p.synthesis_dir / "stats.json")
    return {
        **p.meta.model_dump(),
        "n_documents": len(docs),
        "n_words": sum(len(d.text.split()) for d in docs),
        "n_groups": len(p.groups()),
        "n_eval": len(p.eval_set()),
        "synthesis": stats and {k: stats[k] for k in ("n_final", "by_step", "n_chunks", "n_groups")},
        "n_model_runs": len(p.model_runs()),
    }


@app.get("/api/projects")
def list_projects() -> list[dict]:
    return [project_summary(state.store.get(m.id)) for m in state.store.list()]


@app.post("/api/projects")
def create_project(body: ProjectCreate) -> dict:
    return project_summary(state.store.create(body.name, body.description))


@app.get("/api/projects/{pid}")
def get_project(pid: str) -> dict:
    return project_summary(project_or_404(pid))


@app.delete("/api/projects/{pid}")
def delete_project(pid: str) -> dict:
    if any(j.status == "running" for j in state.jobs.list(pid)):
        raise HTTPException(409, "project has running jobs")
    return {"deleted": state.store.delete(pid)}


class MemoryRefUpdate(BaseModel):
    base_url: str | None = None
    model: str | None = None
    checkpoint_path: str | None = None


@app.put("/api/projects/{pid}/memory")
def set_project_memory(pid: str, body: MemoryRefUpdate) -> dict:
    p = project_or_404(pid)
    meta = p.meta
    meta.memory = meta.memory.model_copy(update=body.model_dump())
    p.save_meta(meta)
    return project_summary(p)


# ------------------------------------------------------------------ corpus
@app.get("/api/projects/{pid}/documents")
def list_documents(pid: str, offset: int = 0, limit: int = 50, q: str = "") -> dict:
    docs = project_or_404(pid).documents()
    if q:
        ql = q.lower()
        docs = [d for d in docs if ql in d.title.lower() or ql in d.text.lower()]
    page = docs[offset : offset + limit]
    return {
        "total": len(docs),
        "items": [
            {"id": d.id, "title": d.title, "n_words": len(d.text.split()), "preview": d.text[:300], "meta": d.meta}
            for d in page
        ],
    }


@app.get("/api/projects/{pid}/documents/{doc_id}")
def get_document(pid: str, doc_id: str) -> dict:
    for d in project_or_404(pid).documents():
        if d.id == doc_id:
            return d.model_dump()
    raise HTTPException(404, "document not found")


@app.post("/api/projects/{pid}/documents")
async def upload_documents(pid: str, files: list[UploadFile] = File(...)) -> dict:
    p = project_or_404(pid)
    docs: list[Document] = []
    for f in files:
        try:
            docs += documents_from_upload(f.filename or "upload.txt", await f.read())
        except Exception as exc:
            raise HTTPException(400, f"{f.filename}: {exc}") from exc
    docs = [d for d in docs if d.text.strip()]
    p.add_documents(docs)
    return {"added": len(docs), "project": project_summary(p)}


@app.delete("/api/projects/{pid}/documents/{doc_id}")
def delete_document(pid: str, doc_id: str) -> dict:
    p = project_or_404(pid)
    docs = p.documents()
    p.save_documents([d for d in docs if d.id != doc_id])
    p.save_groups([[x for x in g if x != doc_id] for g in p.groups()])
    return {"deleted": len(docs) - len(p.documents())}


@app.get("/api/projects/{pid}/groups")
def get_groups(pid: str) -> list[list[str]]:
    return project_or_404(pid).groups()


@app.put("/api/projects/{pid}/groups")
def put_groups(pid: str, groups: list[list[str]]) -> dict:
    p = project_or_404(pid)
    ids = {d.id for d in p.documents()}
    bad = sorted({x for g in groups for x in g if x not in ids})
    if bad:
        raise HTTPException(400, f"unknown document ids: {bad[:10]}")
    p.save_groups(groups)
    return {"n_groups": len(groups)}


@app.get("/api/projects/{pid}/chunks/preview")
def chunk_preview(pid: str, window_words: int = 6400, overlap_words: int = 640) -> dict:
    idx = CorpusIndex(project_or_404(pid).documents(), ChunkingConfig(window_words, overlap_words))
    sizes = [len(c.text.split()) for c in idx.chunks]
    return {
        "n_chunks": len(idx.chunks),
        "max_words": max(sizes, default=0),
        "multi_chunk_docs": sum(1 for cs in idx.by_doc.values() if len(cs) > 1),
    }


class MusiqueImport(BaseModel):
    source: str = "bdsaglam/musique"
    config: str | None = "answerable"
    split: str = "validation"
    n_questions: int = 100
    negatives_ratio: float = 1.0
    seed: int = 0
    replace: bool = True


@app.post("/api/projects/{pid}/import/musique")
async def import_musique(pid: str, body: MusiqueImport) -> dict:
    p = project_or_404(pid)
    try:
        docs, groups, items = await asyncio.to_thread(
            load_musique, body.source, body.split, body.config, body.n_questions, body.negatives_ratio, body.seed
        )
    except Exception as exc:
        raise HTTPException(400, f"could not load MuSiQue: {exc}") from exc
    if body.replace:
        p.save_documents(docs)
        p.save_groups(groups)
        p.save_eval_set(items)
    else:
        p.add_documents(docs)
        p.save_groups(p.groups() + groups)
        p.save_eval_set(p.eval_set() + items)
    return project_summary(p)


# ------------------------------------------------------------------ eval set
@app.get("/api/projects/{pid}/eval-set")
def get_eval_set(pid: str) -> list[dict]:
    return [i.model_dump() for i in project_or_404(pid).eval_set()]


@app.post("/api/projects/{pid}/eval-set")
async def upload_eval_set(pid: str, file: UploadFile = File(...), replace: bool = True) -> dict:
    p = project_or_404(pid)
    try:
        items = eval_items_from_jsonl(await file.read())
    except Exception as exc:
        raise HTTPException(400, f"invalid eval set: {exc}") from exc
    p.save_eval_set(items if replace else p.eval_set() + items)
    return {"n_eval": len(p.eval_set())}


@app.put("/api/projects/{pid}/eval-set")
def put_eval_set(pid: str, items: list[EvalItem]) -> dict:
    p = project_or_404(pid)
    p.save_eval_set(items)
    return {"n_eval": len(items)}


# ------------------------------------------------------------------ synthesis
@app.post("/api/projects/{pid}/synthesis")
async def start_synthesis(pid: str, cfg: SynthesisConfig) -> Job:
    p = project_or_404(pid)
    if not p.documents():
        raise HTTPException(400, "the project has no documents")
    if j := state.jobs.active(pid, "synthesis"):
        raise HTTPException(409, f"synthesis already running ({j.id})")
    if j := state.jobs.gpu_busy():
        raise HTTPException(409, f"a training job is using the GPU ({j.id})")

    async def run(job: Job, progress) -> Any:
        gen = build_models(get_settings())["generator"]
        write_json(p.synthesis_dir / "config.json", cfg.model_dump())
        pipe = SynthesisPipeline(gen, cfg, p.synthesis_dir, progress)
        stats = await pipe.run(p.documents(), p.groups())
        stats["generator_usage"] = getattr(gen, "usage", None) and gen.usage.as_dict()
        write_json(p.synthesis_dir / "stats.json", stats)
        return stats

    return state.jobs.submit(pid, "synthesis", run, cfg.model_dump())


@app.get("/api/projects/{pid}/synthesis")
def synthesis_status(pid: str) -> dict:
    p = project_or_404(pid)
    return {
        "stats": read_json(p.synthesis_dir / "stats.json"),
        "config": read_json(p.synthesis_dir / "config.json"),
        "n_cached_chunks": len(list((p.synthesis_dir / "chunks").glob("*.json")))
        if (p.synthesis_dir / "chunks").exists()
        else 0,
    }


@app.get("/api/projects/{pid}/qa")
def browse_qa(pid: str, step: str | None = None, q: str = "", offset: int = 0, limit: int = Query(50, le=500)) -> dict:
    p = project_or_404(pid)
    rows = read_jsonl(p.qa_final_path)
    ql = q.lower()
    total, items = 0, []
    for r in rows:
        if step and r.get("step") != step:
            continue
        if ql and ql not in r["question"].lower() and ql not in r["answer"].lower():
            continue
        if offset <= total < offset + limit:
            items.append(r)
        total += 1
    return {"total": total, "items": items}


# ------------------------------------------------------------------ training
class TrainRequest(BaseModel):
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    epochs: float = 3
    lr: float | None = None
    effective_batch: int = 256
    micro_batch: int = 32
    max_len: int = 1024
    lora: bool = False
    lora_rank: int = 8
    lora_alpha: int = 16
    attn: str = "sdpa"
    max_samples: int | None = None
    free_gpu: bool = True  # unload Ollama models + stop the memory server first


@app.post("/api/projects/{pid}/training")
async def start_training(pid: str, req: TrainRequest) -> Job:
    p = project_or_404(pid)
    if not p.qa_final_path.exists():
        raise HTTPException(400, "run synthesis first (no qa_final.jsonl)")
    if j := state.jobs.gpu_busy():
        raise HTTPException(409, f"a training job is already running ({j.id})")
    s = get_settings()
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    out = p.models_dir / run_id
    cmd = [
        python_for_subprocess(s.python_binary),
        "-m",
        "memo.train",
        "--data",
        str(p.qa_final_path.resolve()),
        "--out",
        str(out.resolve()),
        "--base",
        req.base_model,
        "--epochs",
        str(req.epochs),
        "--effective-batch",
        str(req.effective_batch),
        "--micro-batch",
        str(req.micro_batch),
        "--max-len",
        str(req.max_len),
        "--attn",
        req.attn,
    ]
    if req.lr is not None:
        cmd += ["--lr", str(req.lr)]
    if req.lora:
        cmd += ["--lora", "--lora-rank", str(req.lora_rank), "--lora-alpha", str(req.lora_alpha)]
    if req.max_samples:
        cmd += ["--max-samples", str(req.max_samples)]

    async def run(job: Job, progress) -> Any:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run_config.json", {**req.model_dump(), "cmd": cmd, "created_at": time.time()})
        if req.free_gpu:
            await state.memory_server.stop()
            seen = set()
            for role in ("generator", "executive", "judge"):
                for cfg in endpoint_chain(getattr(s, role)):  # a local fallback holds VRAM too
                    if (cfg.base_url, cfg.model) not in seen:
                        seen.add((cfg.base_url, cfg.model))
                        await unload_ollama(cfg)

        def tick() -> None:
            progress({"run_id": run_id, **(read_json(out / "status.json", {}) or {})})

        backend_root = Path(__file__).resolve().parents[2]
        rc = await state.jobs.run_subprocess(job, cmd, out / "train.log", cwd=backend_root, on_tick=tick)
        tick()
        if rc != 0:
            raise RuntimeError(f"training exited with code {rc}; see {out / 'train.log'}")
        return {"run_id": run_id, "out": str(out)}

    return state.jobs.submit(pid, "training", run, {**req.model_dump(), "run_id": run_id})


@app.get("/api/projects/{pid}/models")
def list_models(pid: str) -> list[dict]:
    return project_or_404(pid).model_runs()


@app.get("/api/projects/{pid}/models/{run_id}/log")
def model_log(pid: str, run_id: str, n: int = 200) -> dict:
    p = project_or_404(pid)
    path = (p.models_dir / run_id / "train.log").resolve()
    if p.models_dir.resolve() not in path.parents:
        raise HTTPException(400, "bad run id")
    return {"log": tail_file(path, n)}


# ------------------------------------------------------------------ memory server
class MemoryServerStart(BaseModel):
    checkpoint: str
    port: int = 8001
    device: str = "cuda"
    project_id: str | None = None  # also point that project's memory ref at this server


@app.get("/api/memory-server")
def memory_server_status() -> dict:
    return {**state.memory_server.status(), "log": state.memory_server.tail(80)}


@app.post("/api/memory-server/start")
async def memory_server_start(body: MemoryServerStart) -> dict:
    if j := state.jobs.gpu_busy():
        raise HTTPException(409, f"a training job is using the GPU ({j.id})")
    ckpt = Path(body.checkpoint).resolve()
    data_root = get_settings().data_dir.resolve()
    if data_root not in ckpt.parents:
        raise HTTPException(400, "checkpoint must be inside the data directory")
    try:
        st = await state.memory_server.start(
            python_for_subprocess(get_settings().python_binary), str(ckpt), body.port, device=body.device
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, f"checkpoint not found: {exc}") from exc
    if body.project_id:
        p = project_or_404(body.project_id)
        meta = p.meta
        meta.memory = meta.memory.model_copy(
            update={"base_url": st["base_url"], "model": st["served_name"], "checkpoint_path": str(ckpt)}
        )
        p.save_meta(meta)
    return st


@app.post("/api/memory-server/stop")
async def memory_server_stop() -> dict:
    await state.memory_server.stop()
    return state.memory_server.status()


# ------------------------------------------------------------------ ask (playground)
class AskRequest(BaseModel):
    question: str
    method: str = "memo"
    protocol: ProtocolConfig = Field(default_factory=ProtocolConfig)
    gold: list[str] = []


@app.post("/api/projects/{pid}/ask")
async def ask(pid: str, req: AskRequest) -> dict:
    p = project_or_404(pid)
    if req.method not in METHODS:
        raise HTTPException(400, f"unknown method {req.method}")
    models = build_models(get_settings())
    ev = Evaluator(
        models["executive"],
        memory_model_for(p),
        models["judge"],
        p.documents(),
        get_settings().retrieval,
        EvalConfig(methods=[req.method], protocol=req.protocol),
        cache_dir=p.root / "cache",
    )
    item = EvalItem(id="adhoc", question=req.question, answers=req.gold)
    t0 = time.perf_counter()
    try:
        out = await ev.run_method(req.method, item)
    except Exception as exc:
        raise HTTPException(502, f"{type(exc).__name__}: {exc}") from exc
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    if req.gold:
        from ..evaluate import judge_answer

        out["correct"], out["judge_reason"] = await judge_answer(models["judge"], item, out["answer"])
    return out


@app.post("/api/projects/{pid}/memory/query")
async def query_memory(pid: str, body: dict) -> dict:
    """Ask the Memory model one raw question (useful to probe what it has learned)."""
    p = project_or_404(pid)
    q = str(body.get("question", "")).strip()
    if not q:
        raise HTTPException(400, "question required")
    proto = MemoProtocol(build_models(get_settings())["executive"], memory_model_for(p))
    try:
        (rep,) = await proto.ask_memory([q], float(body.get("temperature", 0.1)))
    except Exception as exc:
        raise HTTPException(502, str(exc)) from exc
    return rep


# ------------------------------------------------------------------ evaluations
@app.post("/api/projects/{pid}/evaluations")
async def start_evaluation(pid: str, cfg: EvalConfig) -> Job:
    p = project_or_404(pid)
    items = p.eval_set()
    if not items:
        raise HTTPException(400, "the project has no evaluation questions")
    unknown = [m for m in cfg.methods if m not in METHODS]
    if unknown:
        raise HTTPException(400, f"unknown methods {unknown}")
    if j := state.jobs.gpu_busy():
        raise HTTPException(409, f"a training job is using the GPU ({j.id})")
    eid = new_id("e_")

    async def run(job: Job, progress) -> Any:
        s = get_settings()
        models = build_models(s)
        ev = Evaluator(
            models["executive"],
            memory_model_for(p),
            models["judge"],
            p.documents(),
            s.retrieval,
            cfg,
            cache_dir=p.root / "cache",
        )
        meta = {
            "id": eid,
            "created_at": time.time(),
            "memory": p.meta.memory.model_dump(),
            "models": {
                r: getattr(s, r).model if r != "memory" else (p.meta.memory.model or s.memory.model)
                for r in ("executive", "memory", "judge")
            },
            "fallback_models": {
                r: getattr(s, r).fallback.model for r in ("executive", "judge") if getattr(s, r).fallback
            },
        }
        doc = await ev.run(items, p.evals_dir / f"{eid}.json", meta, progress)
        # Answers that came from a fallback model are not comparable with the primary's: record it.
        fallback_usage = {}
        for r in ("executive", "judge"):
            usage = getattr(models[r], "usage", None)
            u = usage.as_dict() if usage is not None else {}
            if u.get("fallback_calls"):
                fallback_usage[r] = u
        if fallback_usage:
            doc["fallback_usage"] = fallback_usage
            write_json(p.evals_dir / f"{eid}.json", doc)
        return {"id": eid, "summary": doc["summary"], "fallback_usage": fallback_usage}

    return state.jobs.submit(pid, "evaluation", run, {**cfg.model_dump(), "eval_id": eid})


@app.get("/api/projects/{pid}/evaluations")
def list_evaluations(pid: str) -> list[dict]:
    return project_or_404(pid).evaluations()


@app.get("/api/projects/{pid}/evaluations/{eid}")
def get_evaluation(pid: str, eid: str) -> dict:
    data = project_or_404(pid).evaluation(eid)
    if data is None:
        raise HTTPException(404, "evaluation not found")
    return data


@app.delete("/api/projects/{pid}/evaluations/{eid}")
def delete_evaluation(pid: str, eid: str) -> dict:
    p = project_or_404(pid)
    if p.evaluation(eid) is None:
        raise HTTPException(404, "evaluation not found")
    (p.evals_dir / f"{eid}.json").unlink()
    return {"deleted": True}


# ------------------------------------------------------------------ jobs
@app.get("/api/jobs")
def list_jobs(project_id: str | None = None) -> list[Job]:
    return state.jobs.list(project_id)


@app.get("/api/jobs/{jid}")
def get_job(jid: str) -> Job:
    j = state.jobs.get(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@app.post("/api/jobs/{jid}/cancel")
async def cancel_job(jid: str) -> dict:
    if not state.jobs.get(jid):
        raise HTTPException(404, "job not found")
    return {"cancelled": await state.jobs.cancel(jid)}
