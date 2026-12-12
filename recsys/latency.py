"""Time the API endpoints on the real model, one request at a time.

Run:  python -m recsys.latency        (needs artifacts/recommender.joblib; writes docs/latency.md)

Requests go through FastAPI's in-process test client, so the numbers include routing,
validation and JSON, but not a network. They are from whatever machine runs this.
"""
import os
import platform
import time

import numpy as np
from fastapi.testclient import TestClient

from recsys.api import DEFAULT_ARTIFACT, create_app
from recsys.data import ROOT
from recsys.service import Recommender

REQUESTS = 200
WARMUP = 10
K = 10


def percentiles(milliseconds):
    return {f"p{q}": float(np.percentile(milliseconds, q)) for q in (50, 95, 99)} | {"mean": float(np.mean(milliseconds))}


def time_calls(calls):
    for call in calls[:WARMUP]:
        call()
    out = []
    for call in calls[WARMUP:]:
        started = time.perf_counter()
        response = call()
        out.append((time.perf_counter() - started) * 1000)
        assert response.status_code == 200, response.text
    return percentiles(out)


def main():
    path = os.environ.get("RECSYS_ARTIFACT", DEFAULT_ARTIFACT)
    recommender = Recommender.load(path)
    rng = np.random.default_rng(0)
    readers = [int(r) for r in rng.choice(sorted(recommender.readers), size=REQUESTS + WARMUP, replace=False)]
    titles = [recommender.items[i] for i in rng.choice(len(recommender.items), size=REQUESTS + WARMUP, replace=False)]
    popular = [recommender.items[i] for i in np.argsort(-recommender.popularity)[:200]]
    five = [list(rng.choice(popular, size=5, replace=False)) for _ in range(REQUESTS + WARMUP)]

    with TestClient(create_app(recommender)) as client:
        runs = {
            f"GET /recommend/user/{{id}}?k={K}": [lambda r=r: client.get(f"/recommend/user/{r}", params={"k": K}) for r in readers],
            f"POST /recommend/history, 5 books, k={K}": [lambda t=t: client.post("/recommend/history", json={"titles": t, "k": K}) for t in five],
            f"POST /recommend/history, no books, k={K}": [lambda: client.post("/recommend/history", json={"titles": [], "k": K})] * (REQUESTS + WARMUP),
            f"GET /similar?title=...&k={K}": [lambda t=t: client.get("/similar", params={"title": t, "k": K}) for t in titles],
            f"GET /popular?k={K}": [lambda: client.get("/popular", params={"k": K})] * (REQUESTS + WARMUP),
        }
        results = {name: time_calls(calls) for name, calls in runs.items()}

    lines = ["# API latency", "",
             f"{REQUESTS} sequential requests per endpoint after {WARMUP} warm-up calls, on the real model "
             f"({len(recommender.readers):,} readers, {len(recommender.items):,} titles). Milliseconds, through FastAPI's in-process test client "
             "(routing, validation and JSON included, no network).", "",
             f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}, {platform.system()}.", "",
             "| Endpoint | p50 | p95 | p99 | mean |", "|---|---|---|---|---|"]
    lines += [f"| `{name}` | {r['p50']:.0f} | {r['p95']:.0f} | {r['p99']:.0f} | {r['mean']:.0f} |" for name, r in results.items()]
    lines += ["", "Requests are served one at a time (a lock guards the shared model), so throughput is about 1000 divided by the mean. "
              "Numbers from a different machine will differ; rerun `python -m recsys.latency` to measure yours.", ""]
    report = "\n".join(lines)
    (ROOT / "docs" / "latency.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
