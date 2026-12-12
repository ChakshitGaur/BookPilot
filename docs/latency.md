# API latency

200 sequential requests per endpoint after 10 warm-up calls, on the real model (7,233 readers, 13,628 titles). Milliseconds, through FastAPI's in-process test client (routing, validation and JSON included, no network).

Machine: Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, 8 logical CPUs, Python 3.14.5, Windows.

| Endpoint | p50 | p95 | p99 | mean |
|---|---|---|---|---|
| `GET /recommend/user/{id}?k=10` | 2 | 2 | 3 | 2 |
| `POST /recommend/history, 5 books, k=10` | 17 | 20 | 21 | 17 |
| `POST /recommend/history, no books, k=10` | 3 | 4 | 4 | 3 |
| `GET /similar?title=...&k=10` | 3 | 4 | 4 | 3 |
| `GET /popular?k=10` | 3 | 3 | 4 | 3 |

Requests are served one at a time (a lock guards the shared model), so throughput is about 1000 divided by the mean. Numbers from a different machine will differ; rerun `python -m recsys.latency` to measure yours.
