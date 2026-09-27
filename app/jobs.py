"""In-process background jobs for ingest and training.

Training takes minutes, so it cannot run inside a request. This is deliberately
the simplest thing that works for a single-clinic deployment: a thread per job
and a bounded in-memory registry. A multi-worker deployment would replace this
with a real queue, and the interface here is small enough to make that swap easy.
"""
from __future__ import annotations

import threading
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

MAX_JOBS = 40


@dataclass
class Job:
    id: str
    kind: str
    label: str
    status: str = "queued"          # queued | running | done | failed
    started_at: str = ""
    finished_at: str = ""
    lines: list[str] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.lines.append(f"[{stamp}] {message}")

    @property
    def is_active(self) -> bool:
        return self.status in {"queued", "running"}

    def to_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "label": self.label,
            "status": self.status, "started_at": self.started_at,
            "finished_at": self.finished_at, "lines": self.lines,
            "result": self.result, "error": self.error,
        }


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()

    def create(self, kind: str, label: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, label=label)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > MAX_JOBS:
                stale = self._order.pop(0)
                self._jobs.pop(stale, None)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def recent(self, limit: int = 12) -> list[Job]:
        with self._lock:
            ids = list(reversed(self._order))[:limit]
        return [self._jobs[i] for i in ids if i in self._jobs]

    def any_active(self) -> bool:
        return any(j.is_active for j in self._jobs.values())

    def run(self, job: Job, fn: Callable[[Job], dict]) -> None:
        """Run `fn` on a worker thread, recording status and any traceback."""
        def _target() -> None:
            job.status = "running"
            job.started_at = datetime.now().isoformat(timespec="seconds")
            try:
                job.result = fn(job) or {}
                job.status = "done"
                job.log("finished")
            except Exception as exc:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.log(f"FAILED - {job.error}")
                job.lines.extend(traceback.format_exc().strip().splitlines()[-6:])
            finally:
                job.finished_at = datetime.now().isoformat(timespec="seconds")

        threading.Thread(target=_target, daemon=True, name=f"job-{job.id}").start()


registry = JobRegistry()
