"""HTTP API in front of one campaign worker.

The server process does not load TensorFlow or DNABERT. Each campaign is a
subprocess, so a health check still answers while generation is running.
Only one campaign runs at a time. Two more may wait; further posts receive 429.
"""

import json
import subprocess
import sys
import threading
import uuid
from queue import Queue

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference.checkpoints import CHECKPOINTS, DEFAULT_N, MAX_N, REPO_ROOT

QUEUE_LIMIT = 2


class CampaignIn(BaseModel):
    checkpoint: str
    n: int = Field(DEFAULT_N, ge=1, le=MAX_N)
    seed: int = Field(1, ge=0)


class CampaignService:
    """Single-flight queue of CLI campaign subprocesses."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}
        self._queue: Queue[str] = Queue(maxsize=QUEUE_LIMIT)
        self._lock = threading.Lock()
        self._running = False
        self._thread = threading.Thread(target=self._loop, name="campaign-worker", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def waiting(self) -> int:
        return self._queue.qsize()

    def submit(self, body: CampaignIn) -> dict:
        if body.checkpoint not in CHECKPOINTS:
            known = ", ".join(sorted(CHECKPOINTS))
            raise HTTPException(
                status_code=400, detail=f"Unknown checkpoint. Choose one of: {known}."
            )
        job_id = uuid.uuid4().hex[:12]
        output_dir = REPO_ROOT / "generated" / "inference" / job_id
        job = {
            "id": job_id,
            "status": "queued",
            "checkpoint": body.checkpoint,
            "n": body.n,
            "seed": body.seed,
            "output_dir": str(output_dir),
            "result": None,
            "error": None,
        }
        with self._lock:
            if self._queue.full():
                raise HTTPException(
                    status_code=429,
                    detail="A campaign is already running and the wait queue is full.",
                )
            self._jobs[job_id] = job
            self._queue.put_nowait(job_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        return {"id": job_id, "status": "queued"}

    def get(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown campaign id.")
        return {
            "id": job["id"],
            "status": job["status"],
            "checkpoint": job["checkpoint"],
            "n": job["n"],
            "seed": job["seed"],
            "result": job["result"],
            "error": job["error"],
        }

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self._jobs[job_id]
            self._running = True
            job["status"] = "running"
            try:
                self._execute(job)
            finally:
                self._running = False
                self._queue.task_done()

    def _execute(self, job: dict) -> None:
        output_dir = job["output_dir"]
        command = [
            sys.executable,
            "-m",
            "inference.cli",
            "run",
            "--checkpoint",
            job["checkpoint"],
            "--n",
            str(job["n"]),
            "--seed",
            str(job["seed"]),
            "--output-dir",
            output_dir,
        ]
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        log_path = f"{output_dir}/worker.log"
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write(completed.stdout)
            handle.write("\n")
            handle.write(completed.stderr)
        if completed.returncode != 0:
            job["status"] = "failed"
            job["error"] = (completed.stderr or completed.stdout or "campaign failed").strip()[
                -4000:
            ]
            return
        result_path = f"{output_dir}/result.json"
        with open(result_path, encoding="utf-8") as handle:
            job["result"] = json.load(handle)
        job["status"] = "succeeded"


service = CampaignService()
app = FastAPI(title="DNAzymesGEN inference", version="1")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "campaign_running": service.running, "waiting": service.waiting}


@app.post("/v1/campaigns", status_code=202)
def create_campaign(body: CampaignIn) -> dict:
    return service.submit(body)


@app.get("/v1/campaigns/{job_id}")
def read_campaign(job_id: str) -> dict:
    return service.get(job_id)
