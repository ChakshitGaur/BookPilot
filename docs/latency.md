# API latency

200 sequential requests per endpoint after 10 warm-up calls, on the real model (7,233 readers, 13,628 titles). Milliseconds, through FastAPI's in-process test client (routing, validation and JSON included, no network).

Machine: Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, 8 logical CPUs, Python 3.14.5, Windows.

| Endpoint | p50 | p95 | p99 | mean |
|---|---|---|---|---|
| `GET /recommend/user/{id}?k=10` | 94 | 128 | 138 | 96 |
| `POST /recommend/history, 5 books, k=10` | 126 | 166 | 176 | 132 |
| `POST /recommend/history, no books, k=10` | 93 | 98 | 104 | 93 |
| `GET /similar?title=...&k=10` | 4 | 7 | 9 | 5 |
| `GET /popular?k=10` | 3 | 6 | 6 | 3 |

Requests are served one at a time (a lock guards the shared model), so throughput is about 1000 divided by the mean. Numbers from a different machine will differ; rerun `python -m recsys.latency` to measure yours.
