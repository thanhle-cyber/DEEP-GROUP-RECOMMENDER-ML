# CineMatch experiment protocol

This document freezes the main evaluation contract. Change it only before a
new, explicitly versioned experiment series.

## Split

For each user, sort interactions by `(timestamp, item_id)`. Reserve the newest
10% for test and the preceding 10% for validation, while retaining at least one
training interaction. Users with no relevant held-out item are excluded from
the ranking denominator and their count is reported.

## Relevance and candidates

- Relevant: explicit rating `>= 4/5` in the held-out split.
- Exclude: every item observed for that user in train.
- Include: every relevant held-out positive.
- Negatives: deterministic sample using `seed + 1_000_003 × user_index`.
- Main run: 100 negatives/user; quick smoke run: 30.
- Tie break: score descending, then item index ascending.

All compared models receive exactly the same per-user candidate set.

## Metrics

- Recall@10: held-out relevant items recovered in Top 10.
- NDCG@10: binary-gain discounted ranking quality.
- Hit Rate@10: users with at least one relevant Top-10 hit.
- Coverage: unique recommended items divided by catalog size.
- RMSE/MAE: diagnostic explicit-rating metrics, not primary ranking metrics.

## Feature leakage controls

- User history vectors use train interactions only.
- Simulated preference text uses liked genres from train only.
- Text encoders are frozen and their model name is stored in the artifact.
- Normalization statistics and ID mappings are derived before model fitting and
  versioned with the dataset/artifact.

## Group protocol

Hard constraints run before scoring. Movies seen by any member are excluded.
Member scores are aggregated using the selected strategy. Report average
satisfaction, minimum satisfaction, disagreement and retained-candidate rate.

Average Without Misery uses a configurable threshold whose default is `2.5/5`.
