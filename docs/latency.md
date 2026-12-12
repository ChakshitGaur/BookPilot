# API latency

200 sequential requests per endpoint after 10 warm-up calls, on the real model (7,233 readers, 13,628 titles). Milliseconds, through FastAPI's in-process test client (routing, validation and JSON included, no network).

Machine: Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, 8 logical CPUs, Python 3.14.5, Windows.

| Endpoint | p50 | p95 | p99 | mean |
|---|---|---|---|---|
| `GET /recommend/user/{id}?k=10` | 2 | 3 | 4 | 3 |
| `POST /recommend/history, 5 books, k=10` | 19 | 20 | 21 | 19 |
| `POST /recommend/history, no books, k=10` | 2 | 3 | 4 | 2 |
| `GET /similar?title=...&k=10` | 2 | 2 | 3 | 2 |
| `GET /popular?k=10` | 2 | 3 | 3 | 2 |

Requests are served one at a time (a lock guards the shared model), so throughput is about 1000 divided by the mean. Numbers from a different machine will differ; rerun `python -m recsys.latency` to measure yours.
