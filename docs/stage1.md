# Stage 1: candidate retrieval

Goal: put as many of a reader's hidden books as possible among 200 candidates. Settings were chosen on a validation split cut from the training data (7,233 readers); the final table below is the first and only time the real test books (7,233 readers) are used.

## Validation (choosing settings)

| KNN neighbours | recall@10 | recall@200 | hit rate@200 |
|---|---|---|---|
| 50 neighbours | 0.0496 | 0.1703 | 51.8% |
| 100 neighbours | 0.0474 | 0.1742 | 52.4% |
| 200 neighbours | 0.0437 | 0.1754 | 52.3% |
| 400 neighbours | 0.0413 | 0.1774 | 53.0% |

| SVD components | recall@10 | recall@200 | hit rate@200 |
|---|---|---|---|
| 8 components | 0.0288 | 0.2004 | 58.3% |
| 16 components | 0.0342 | 0.2098 | 59.7% |
| 32 components | 0.0365 | 0.2102 | 59.6% |
| 64 components | 0.0391 | 0.2040 | 58.4% |
| 128 components | 0.0426 | 0.1952 | 57.4% |

| Blend (KNN weight 1) | recall@10 | recall@200 | hit rate@200 |
|---|---|---|---|
| SVD weight 0.0, popularity weight 0.0 | 0.0413 | 0.1774 | 53.0% |
| SVD weight 0.0, popularity weight 0.3 | 0.0440 | 0.1969 | 56.8% |
| SVD weight 0.0, popularity weight 1.0 | 0.0395 | 0.2144 | 60.4% |
| SVD weight 0.0, popularity weight 2.0 | 0.0254 | 0.2080 | 59.7% |
| SVD weight 0.5, popularity weight 0.0 | 0.0482 | 0.2129 | 59.6% |
| SVD weight 0.5, popularity weight 0.3 | 0.0487 | 0.2213 | 60.8% |
| SVD weight 0.5, popularity weight 1.0 | 0.0399 | 0.2281 | 62.5% |
| SVD weight 0.5, popularity weight 2.0 | 0.0292 | 0.2189 | 61.1% |
| SVD weight 1.0, popularity weight 0.0 | 0.0469 | 0.2271 | 61.8% |
| SVD weight 1.0, popularity weight 0.3 | 0.0445 | 0.2309 | 62.2% |
| SVD weight 1.0, popularity weight 1.0 | 0.0398 | 0.2350 | 63.3% |
| SVD weight 1.0, popularity weight 2.0 | 0.0313 | 0.2244 | 61.9% |
| SVD weight 2.0, popularity weight 0.0 | 0.0428 | 0.2324 | 62.4% |
| SVD weight 2.0, popularity weight 0.3 | 0.0415 | 0.2345 | 62.9% |
| SVD weight 2.0, popularity weight 1.0 | 0.0386 | 0.2369 | 63.6% |
| SVD weight 2.0, popularity weight 2.0 | 0.0349 | 0.2291 | 62.7% |

Chosen: {'neighbours': 400, 'components': 32, 'weights': {'knn': 1.0, 'svd': 2.0, 'pop': 1.0}}

## Test (final)

| Retriever | recall@10 | recall@200 | hit rate@200 |
|---|---|---|---|
| KNN alone | 0.0596 | 0.2397 | 67.6% |
| SVD alone | 0.0425 | 0.2341 | 67.7% |
| Popularity alone | 0.0220 | 0.1590 | 55.8% |
| **Stage 1 blend** | 0.0448 | 0.2658 | 72.2% |

Time for one retriever including fitting, over 7,233 readers: KNN alone 9s, SVD alone 6s, Popularity alone 6s, Stage 1 blend 11s.

Reading it: recall@200 is the ceiling for stage 2. If the blend finds a hidden book for 72% of readers, the ranker cannot help the other 28%.

## Notes

- The grid ends at 400 neighbours, SVD weight 2.0 and popularity weight 2.0, and the best blends sit near those edges. The top settings differ by less than 0.01 recall@200, so read them as a plateau, not a sharp optimum.
- A first run with a narrower grid chose different settings (200 neighbours, SVD weight 1.0, popularity weight 0.3), which scored recall@200 0.2748 on the test books against 0.2658 here. The settings were kept as chosen by validation under the wider grid; the test books were not used to pick between them.
- The blend is tuned for recall@200, so its own top 10 is worse than KNN alone. Putting the right books at the top is stage 2's job.
