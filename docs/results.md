# Results

7,233 readers, 20% of each reader's books hidden (seed 42); 13,628 titles; 10-core (readers with at least 10 interactions, titles with at least 10). Higher is better for every column except head share.

| Model | recall@10 | ndcg@10 | hit rate@10 | recall@20 | ndcg@20 | catalog coverage@10 | head share@10 | readers answered |
|---|---|---|---|---|---|---|---|---|
| Random | 0.0010 | 0.0011 | 0.0087 | 0.0017 | 0.0014 | 99.4% | 1.0% | 100.0% |
| Popularity | 0.0220 | 0.0298 | 0.1506 | 0.0348 | 0.0327 | 0.3% | 100.0% | 100.0% |
| Original BookPilot (cosine v0) | 0.0161 | 0.0224 | 0.1265 | 0.0261 | 0.0247 | 1.0% | 79.1% | 81.0% |
| Item-item KNN (all data) | 0.0663 | 0.0764 | 0.2990 | 0.0928 | 0.0829 | 45.3% | 39.1% | 100.0% |
| Stage 1 blend (top 10 of its candidates) | 0.0448 | 0.0536 | 0.2509 | 0.0697 | 0.0594 | 6.8% | 88.0% | 100.0% |
| Two-stage (stage 1 + ranker) | 0.0812 | 0.0962 | 0.3563 | 0.1122 | 0.1028 | 29.1% | 49.3% | 100.0% |

How to read the extra columns:
- **Catalog coverage@10**: share of all 13,628 titles that appear in at least one reader's top 10. Low means the same few books are shown to everyone.
- **Head share@10**: share of recommended slots filled by the 136 most popular titles (the top 1%). For comparison, 10.2% of the books readers actually picked are in that group, so a model far above that is leaning on popularity.
- **Readers answered**: share of readers who got at least one recommendation; a reader with none scores 0.

A reader's score is the mean over all test readers. Hidden books are chosen at random per reader because the data has no timestamps.
