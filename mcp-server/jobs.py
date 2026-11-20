"""Job manager for the mcpar MCP server (spec section 10.1).

Each job lives in  <MCPAR_JOBS_DIR>/<job_id>/{config.json,result.json,stdout.log,stderr.log,status.json}.
Processes are started with asyncio.create_subprocess_exec (never a shell) in their own session so a
timeout or cancel can kill the whole process group (mpirun + all ranks).
"""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TERMINAL = {"done", "failed", "cancelled"}


def _env_num(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ValueError(f"environment variable {name}={raw!r} is not a number") from e


@dataclass(frozen=True)
class Limits:
    max_ranks: int = 8
    max_threads: int = 8
    max_paths: float = 5e9
    max_runtime_s: float = 600.0
    max_concurrent_jobs: int = 2
    sync_paths: float = 5e7

    @classmethod
    def from_env(cls) -> "Limits":
        return cls(
            max_ranks=int(_env_num("MCPAR_MAX_RANKS", 8)),
            max_threads=int(_env_num("MCPAR_MAX_THREADS", 8)),
            max_paths=_env_num("MCPAR_MAX_PATHS", 5e9),
            max_runtime_s=_env_num("MCPAR_MAX_RUNTIME_S", 600),
            max_concurrent_jobs=int(_env_num("MCPAR_MAX_CONCURRENT_JOBS", 2)),
            sync_paths=_env_num("MCPAR_SYNC_PATHS", 5e7),
        )

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Job:
    job_id: str
    kind: str  # price | var | benchmark
    dir: Path
    argv: list[str]
    env: dict[str, str]
    timeout_s: float
    params: dict[str, Any]
    expected_work: float = 0.0  # paths x passes, for the progress estimate
    workers: int = 1
    state: str = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    returncode: int | None = None
    error: str | None = None
    proc: asyncio.subprocess.Process | None = None
    task: asyncio.Task | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    post: Any = None  # optional async callable run after a successful process (benchmarks)

    def status(self, throughput: float | None) -> dict[str, Any]:
        now = time.time()
        elapsed = (self.finished or now) - self.started if self.started else 0.0
        progress: float | None
        if self.state == "done":
            progress = 1.0
        elif self.state == "running" and throughput and self.expected_work:
            est = self.expected_work / (throughput * self.workers)
            progress = round(min(0.99, elapsed / est), 3) if est > 0 else None
        elif self.state == "queued":
            progress = 0.0
        else:
            progress = None
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "state": self.state,
            "progress_estimate": progress,
            "elapsed_s": round(elapsed, 3),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.created)),
            "timeout_s": self.timeout_s,
            "returncode": self.returncode,
            "error": self.error,
            "params": self.params,
        }


class JobManager:
    def __init__(self, jobs_dir: Path, limits: Limits):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.limits = limits
        self.jobs: dict[str, Job] = {}
        self._sem: asyncio.Semaphore | None = None
        self.throughput: float | None = None  # observed paths/s per worker (from finished jobs)

    @property
    def sem(self) -> asyncio.Semaphore:
        if self._sem is None:  # created lazily inside the running event loop
            self._sem = asyncio.Semaphore(self.limits.max_concurrent_jobs)
        return self._sem

    # ------------------------------------------------------------------------------------------
    def create(self, kind: str, argv_builder, config: dict | None, params: dict, *, timeout_s: float,
               env: dict[str, str] | None = None, expected_work: float = 0.0, workers: int = 1, post=None) -> Job:
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = self.jobs_dir / job_id
        d.mkdir(parents=True)
        if config is not None:
            (d / "config.json").write_text(json.dumps(config, indent=2))
        argv = argv_builder(d)
        job = Job(job_id=job_id, kind=kind, dir=d, argv=argv, env=env or dict(os.environ), timeout_s=timeout_s,
                  params=params, expected_work=expected_work, workers=workers, post=post)
        (d / "argv.txt").write_text(shlex.join(argv) + "\n")
        self.jobs[job_id] = job
        self._persist(job)
        job.task = asyncio.get_running_loop().create_task(self._run(job))
        return job

    async def wait(self, job: Job, timeout: float | None = None) -> None:
        await asyncio.wait_for(job.done_event.wait(), timeout)

    def get(self, job_id: str) -> Job:
        if not isinstance(job_id, str) or job_id not in self.jobs:
            known = self._load_from_disk(job_id)
            if known is None:
                raise KeyError(f"unknown job_id '{job_id}'")
            return known
        return self.jobs[job_id]

    def status(self, job_id: str) -> dict[str, Any]:
        return self.get(job_id).status(self.throughput)

    def result(self, job_id: str) -> dict[str, Any] | None:
        job = self.get(job_id)
        p = job.dir / "result.json"
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)[:limit]
        return [{k: v for k, v in j.status(self.throughput).items() if k != "params"} for j in jobs]

    async def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job.state in TERMINAL:
            return {"job_id": job_id, "cancelled": False, "state": job.state, "message": f"job already {job.state}"}
        job.state = "cancelled"
        job.error = "cancelled by request"
        self._kill(job)
        if job.task and not job.task.done():
            job.task.cancel()
            try:
                await job.task
            except (asyncio.CancelledError, Exception):
                pass
        job.finished = job.finished or time.time()
        self._persist(job)
        job.done_event.set()
        return {"job_id": job_id, "cancelled": True, "state": "cancelled"}

    async def shutdown(self) -> None:
        for job in list(self.jobs.values()):
            if job.state not in TERMINAL:
                await self.cancel(job.job_id)

    # ------------------------------------------------------------------------------------------
    async def _run(self, job: Job) -> None:
        try:
            async with self.sem:
                if job.state == "cancelled":
                    return
                job.state = "running"
                job.started = time.time()
                self._persist(job)
                with open(job.dir / "stdout.log", "wb") as out, open(job.dir / "stderr.log", "wb") as err:
                    job.proc = await asyncio.create_subprocess_exec(
                        *job.argv, stdout=out, stderr=err, stdin=asyncio.subprocess.DEVNULL,
                        env=job.env, cwd=str(job.dir), start_new_session=True)
                    try:
                        job.returncode = await asyncio.wait_for(job.proc.wait(), timeout=job.timeout_s)
                    except asyncio.TimeoutError:
                        self._kill(job)
                        await job.proc.wait()
                        job.state = "failed"
                        job.error = f"timeout: exceeded {job.timeout_s:.0f} s (MCPAR_MAX_RUNTIME_S); process group killed"
                        return
                if job.returncode == 0:
                    if job.post is not None:
                        await job.post(job)
                    job.state = "done"
                    self._update_throughput(job)
                else:
                    job.state = "failed"
                    job.error = self._error_from(job)
        except asyncio.CancelledError:
            self._kill(job)
            job.state = "cancelled"
            raise
        except Exception as e:  # noqa: BLE001 - surfaced to the client as job error
            job.state = "failed"
            job.error = f"{type(e).__name__}: {e}"
        finally:
            job.finished = time.time()
            self._persist(job)
            job.done_event.set()

    def _kill(self, job: Job) -> None:
        p = job.proc
        if p is None or p.returncode is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError:
            p.kill()
            return

        async def _escalate():
            await asyncio.sleep(3)
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        asyncio.get_running_loop().create_task(_escalate())

    def _error_from(self, job: Job) -> str:
        msg = f"engine exited with code {job.returncode}"
        for name in ("result.json", "stdout.log"):
            p = job.dir / name
            try:
                d = json.loads(p.read_text())
                if d.get("status") == "error":
                    return f"{msg}: {d['error']['message']}"
            except Exception:  # noqa: BLE001
                continue
        tail = (job.dir / "stderr.log").read_text(errors="replace")[-600:] if (job.dir / "stderr.log").exists() else ""
        return f"{msg}. stderr tail: {tail.strip()}" if tail.strip() else msg

    def _update_throughput(self, job: Job) -> None:
        r = self.result(job.job_id) or {}
        t = (r.get("timing") or {}).get("total_s")
        if t and job.expected_work and job.kind in ("price", "var"):
            tp = job.expected_work / (t * job.workers)
            self.throughput = tp if self.throughput is None else 0.5 * (self.throughput + tp)

    def _persist(self, job: Job) -> None:
        (job.dir / "status.json").write_text(json.dumps(job.status(self.throughput), indent=2))

    def _load_from_disk(self, job_id: str) -> Job | None:
        """Jobs from a previous server process: read-only view from status.json."""
        if not isinstance(job_id, str) or "/" in job_id or ".." in job_id:
            return None
        d = self.jobs_dir / job_id
        st = d / "status.json"
        if not st.exists():
            return None
        s = json.loads(st.read_text())
        job = Job(job_id=job_id, kind=s.get("kind", "?"), dir=d, argv=[], env={}, timeout_s=s.get("timeout_s", 0),
                  params=s.get("params", {}))
        job.state = s["state"] if s["state"] in TERMINAL else "failed"
        if s["state"] not in TERMINAL:
            job.error = "server restarted while job was running"
        job.error = job.error or s.get("error")
        job.returncode = s.get("returncode")
        job.done_event.set()
        self.jobs[job_id] = job
        return job
