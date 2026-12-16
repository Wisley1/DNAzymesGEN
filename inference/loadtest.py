"""Load the local inference API and record latency.

The campaign mode posts ``/v1/campaigns`` and polls until the job finishes.
That latency is the end-to-end time of generate, classify, and the quartile.
The health mode only hits ``GET /health``.
"""

import argparse
import csv
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _request(method: str, url: str, payload: bytes | None, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=payload, method=method)
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _percentiles(values: list[float]) -> dict:
    ordered = sorted(values)

    def pick(fraction: float) -> float:
        if not ordered:
            return 0.0
        if len(ordered) == 1:
            return ordered[0]
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1 - weight) + ordered[upper] * weight

    return {
        "n": len(values),
        "p50_sec": pick(0.50),
        "p95_sec": pick(0.95),
        "mean_sec": statistics.fmean(values) if values else 0.0,
        "errors": 0,
    }


def _health_once(base_url: str, timeout: float) -> tuple[float, bool]:
    started = time.perf_counter()
    status, _body = _request("GET", f"{base_url}/health", None, timeout)
    return time.perf_counter() - started, status == 200


def _campaign_once(
    base_url: str, checkpoint: str, n: int, seed: int, timeout: float
) -> tuple[float, bool]:
    import json

    started = time.perf_counter()
    payload = json.dumps({"checkpoint": checkpoint, "n": n, "seed": seed}).encode()
    status, body = _request("POST", f"{base_url}/v1/campaigns", payload, timeout)
    if status != 202:
        return time.perf_counter() - started, False
    job_id = json.loads(body)["id"]
    deadline = started + timeout
    while time.perf_counter() < deadline:
        status, body = _request("GET", f"{base_url}/v1/campaigns/{job_id}", None, timeout)
        if status != 200:
            return time.perf_counter() - started, False
        state = json.loads(body)["status"]
        if state == "succeeded":
            return time.perf_counter() - started, True
        if state == "failed":
            return time.perf_counter() - started, False
        time.sleep(0.5)
    return time.perf_counter() - started, False


def run_load(
    mode: str,
    base_url: str,
    requests: int,
    concurrency: int,
    checkpoint: str,
    n: int,
    timeout: float,
) -> list[dict]:
    """Return one row per request with ``latency_sec`` and ``ok``."""
    rows = []

    def one(index: int) -> dict:
        if mode == "health":
            latency, ok = _health_once(base_url, timeout)
        else:
            latency, ok = _campaign_once(base_url, checkpoint, n, seed=index + 1, timeout=timeout)
        return {"index": index, "mode": mode, "latency_sec": latency, "ok": int(ok)}

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one, index) for index in range(requests)]
        for future in as_completed(futures):
            rows.append(future.result())
    elapsed = time.perf_counter() - started
    for row in rows:
        row["wall_sec"] = elapsed
        row["concurrency"] = concurrency
        row["n"] = n if mode == "campaign" else 0
    rows.sort(key=lambda row: row["index"])
    return rows


def summarize(rows: list[dict]) -> dict:
    latencies = [row["latency_sec"] for row in rows]
    summary = _percentiles(latencies)
    errors = sum(1 for row in rows if not row["ok"])
    wall = rows[0]["wall_sec"] if rows else 0.0
    summary["requests"] = summary.pop("n")
    summary["errors"] = errors
    summary["error_rate"] = errors / len(rows) if rows else 0.0
    summary["rps"] = len(rows) / wall if wall else 0.0
    summary["wall_sec"] = wall
    summary["mode"] = rows[0]["mode"] if rows else ""
    summary["concurrency"] = rows[0]["concurrency"] if rows else 0
    summary["n"] = rows[0]["n"] if rows else 0
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summaries: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = [f"{item['mode']}\nn={item['n']}\nc={item['concurrency']}" for item in summaries]
    p50 = [item["p50_sec"] for item in summaries]
    p95 = [item["p95_sec"] for item in summaries]
    positions = list(range(len(labels)))
    width = 0.36
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar([p - width / 2 for p in positions], p50, width, label="p50")
    axis.bar([p + width / 2 for p in positions], p95, width, label="p95")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Latency, seconds")
    axis.set_title("Inference API latency")
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load-test the local inference API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=["health", "campaign"], required=True)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--checkpoint", default="eds_ft")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    rows = run_load(
        args.mode,
        args.base_url,
        args.requests,
        args.concurrency,
        args.checkpoint,
        args.n,
        args.timeout,
    )
    summary = summarize(rows)
    print(json_summary(summary))
    if args.csv is not None:
        write_csv(args.csv, rows)


def json_summary(summary: dict) -> str:
    import json

    return json.dumps(summary, indent=2)


if __name__ == "__main__":
    main()
