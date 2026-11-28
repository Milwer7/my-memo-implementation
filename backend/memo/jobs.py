"""Background jobs (synthesis / training / evaluation) and the Memory-server process.

Jobs run as asyncio tasks inside the API process; training runs as a subprocess so the GPU
memory is released when it ends. Job records are persisted to ``<data_dir>/jobs/<id>.json`` so
the UI can still show finished/failed jobs after a restart (running ones become "interrupted").
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .storage import new_id, write_json

log = logging.getLogger(__name__)


def _interrupt(proc: asyncio.subprocess.Process) -> None:
    """Ask a child to stop gracefully. Windows asyncio cannot send SIGINT, so terminate there."""
    if os.name == "nt":
        proc.terminate()
    else:
        proc.send_signal(signal.SIGINT)


class Job(BaseModel):
    id: str
    project_id: str | None
    kind: str
    status: str = "pending"  # pending | running | completed | failed | cancelled | interrupted
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict[str, Any] = {}
    result: Any = None
    error: str | None = None
    config: dict[str, Any] = {}


JobFn = Callable[[Job, Callable[[dict], None]], Awaitable[Any]]


class JobManager:
    def __init__(self, data_dir: Path):
        self.dir = data_dir / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.procs: dict[str, asyncio.subprocess.Process] = {}
        for p in self.dir.glob("*.json"):
            try:
                job = Job(**json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
            if job.status in ("pending", "running"):
                job.status = "interrupted"
                job.error = "backend restarted while the job was running"
            self.jobs[job.id] = job

    def _save(self, job: Job) -> None:
        write_json(self.dir / f"{job.id}.json", job.model_dump())

    def list(self, project_id: str | None = None) -> list[Job]:
        js = [j for j in self.jobs.values() if project_id is None or j.project_id == project_id]
        return sorted(js, key=lambda j: j.created_at, reverse=True)

    def get(self, jid: str) -> Job | None:
        return self.jobs.get(jid)

    def active(self, project_id: str | None, kind: str) -> Job | None:
        for j in self.jobs.values():
            if j.project_id == project_id and j.kind == kind and j.status in ("pending", "running"):
                return j
        return None

    def gpu_busy(self) -> Job | None:
        """Training needs the whole GPU; returns any running training job."""
        for j in self.jobs.values():
            if j.kind == "training" and j.status in ("pending", "running"):
                return j
        return None

    def submit(self, project_id: str | None, kind: str, fn: JobFn, config: dict | None = None) -> Job:
        job = Job(id=new_id("j_"), project_id=project_id, kind=kind, created_at=time.time(), config=config or {})
        self.jobs[job.id] = job
        self._save(job)
        last = [0.0]

        def progress(p: dict) -> None:
            job.progress = p
            now = time.time()
            if now - last[0] > 2:  # throttle disk writes
                last[0] = now
                self._save(job)

        async def runner() -> None:
            job.status, job.started_at = "running", time.time()
            self._save(job)
            try:
                job.result = await fn(job, progress)
                job.status = "completed"
            except asyncio.CancelledError:
                job.status = "cancelled"
            except Exception as exc:
                log.exception("job %s failed", job.id)
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
            finally:
                job.finished_at = time.time()
                self._save(job)
                self.tasks.pop(job.id, None)

        self.tasks[job.id] = asyncio.create_task(runner())
        return job

    async def cancel(self, jid: str) -> bool:
        proc = self.procs.get(jid)
        if proc and proc.returncode is None:
            _interrupt(proc)
        task = self.tasks.get(jid)
        if task:
            task.cancel()
            return True
        return False

    async def run_subprocess(
        self,
        job: Job,
        cmd: list[str],
        log_path: Path,
        cwd: Path | None = None,
        on_tick: Callable[[], None] | None = None,
    ) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as logf:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=logf,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(cwd) if cwd else None,
                env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"},
            )
            self.procs[job.id] = proc
            try:
                while proc.returncode is None:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=3)
                    except asyncio.TimeoutError:
                        pass
                    if on_tick:
                        on_tick()
            except asyncio.CancelledError:
                if proc.returncode is None:
                    _interrupt(proc)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=30)
                    except asyncio.TimeoutError:
                        proc.kill()
                raise
            finally:
                self.procs.pop(job.id, None)
        return proc.returncode or 0


class MemoryServer:
    """Starts/stops ``python -m memo.serve_memory`` for a chosen checkpoint."""

    def __init__(self, data_dir: Path):
        self.log_path = data_dir / "logs" / "memory_server.log"
        self.proc: asyncio.subprocess.Process | None = None
        self.info: dict[str, Any] = {}

    def status(self) -> dict[str, Any]:
        running = self.proc is not None and self.proc.returncode is None
        return {
            "running": running,
            **self.info,
            "returncode": None if running or not self.proc else self.proc.returncode,
        }

    async def start(
        self, python: str, checkpoint: str, port: int, served_name: str = "memory", device: str = "cuda"
    ) -> dict[str, Any]:
        await self.stop()
        if not Path(checkpoint).exists():
            raise FileNotFoundError(checkpoint)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = self.log_path.open("ab")
        backend_root = Path(__file__).resolve().parent.parent
        self.proc = await asyncio.create_subprocess_exec(
            python,
            "-m",
            "memo.serve_memory",
            "--model",
            checkpoint,
            "--port",
            str(port),
            "--served-name",
            served_name,
            "--device",
            device,
            stdout=logf,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(backend_root),
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"},
        )
        self.info = {
            "checkpoint": checkpoint,
            "port": port,
            "served_name": served_name,
            "base_url": f"http://127.0.0.1:{port}/v1",
            "pid": self.proc.pid,
            "started_at": time.time(),
        }
        return self.status()

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=20)
            except asyncio.TimeoutError:
                self.proc.kill()
        self.proc = None

    def tail(self, n: int = 200) -> str:
        if not self.log_path.exists():
            return ""
        return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def tail_file(path: Path, n: int = 200) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


def python_for_subprocess(configured: str) -> str:
    return sys.executable if configured in ("", "python") else configured
