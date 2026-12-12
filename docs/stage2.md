# Stage 2: the ranking model

Stage 1 hands over 200 candidates per reader. An XGBoost ranking model (objective `rank:ndcg`) re-orders them. It is trained on a second hold-out cut from the training books, never on the test books, and scored once on them (7,233 readers).

| Model | recall@10 | ndcg@10 | hit rate@10 | recall@20 | ndcg@20 | catalog coverage@10 | head share@10 |
|---|---|---|---|---|---|---|---|
| Stage 1 order (no ranker) | 0.0448 | 0.0536 | 25.1% | 0.0697 | 0.0594 | 6.8% | 88.0% |
| Stage 1 scores only | 0.0651 | 0.0765 | 30.4% | 0.0911 | 0.0821 | 30.9% | 57.2% |
| + title popularity and ratings | 0.0684 | 0.0798 | 31.4% | 0.0955 | 0.0857 | 27.0% | 57.5% |
| + reader activity | 0.0672 | 0.0786 | 31.1% | 0.0958 | 0.0854 | 26.4% | 59.1% |
| + author and year | 0.0812 | 0.0962 | 35.6% | 0.1122 | 0.1028 | 29.1% | 49.3% |

How sure are the differences? Paired bootstrap over the same readers:
- Full ranker vs item-item KNN (the Phase 1 baseline): +0.0149 recall@10 (95% interval +0.0122 to +0.0177)
- Full ranker vs ranker with stage 1 scores only: +0.0161 recall@10 (95% interval +0.0135 to +0.0188)
- Adding author and year (last step): +0.0140 recall@10 (95% interval +0.0115 to +0.0166)
- Ranker WITHOUT author and year vs item-item KNN: +0.0009 recall@10 (95% interval -0.0016 to +0.0033)

An interval that excludes 0 means the gain is unlikely to be noise from which books happened to be hidden.

Reading it: most of the gain over KNN comes from the author and year features, chiefly `author_affinity` (readers keep reading authors and series they already read). That is information the earlier models never saw, so part of the improvement is better inputs, not only a better algorithm. The last bullet above shows what the two-stage design achieves without it.

Upper limit with these 200 candidates (hidden books put first): recall@10 0.2619, recall@20 0.2651.

## What the final model relies on

Share of the model's total split gain (a rough guide, not a causal effect):

- `author_affinity`: 29.7%
- `fused`: 9.5%
- `knn_ratio`: 8.7%
- `pos`: 6.5%
- `i_pop`: 4.5%
- `i_author_pop`: 4.1%
- `pop`: 4.0%
- `i_explicit`: 3.6%

## Cost

Building candidates and features for training and test readers: 19s. Ranker fits: Stage 1 scores only 62 trees in 13s, + title popularity and ratings 103 trees in 19s, + reader activity 87 trees in 20s, + author and year 28 trees in 12s.
